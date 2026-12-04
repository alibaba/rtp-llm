#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpDSparkSampling.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorStates.h"
// REBASE CONFLICT CONTEXT(518707c73): keep new base logits-processor state
// support and add the source branch fused prefill shift/append CUDA helper.
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#include "rtp_llm/cpp/utils/TensorDebugUtils.h"
#include "rtp_llm/cpp/utils/StringUtil.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/MtpFusion.h"
#if USING_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_token_gather.h"
#endif
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>
#include <cstring>
#include <limits>

namespace rtp_llm {
namespace {

torch::Tensor cloneHiddenSlice(const torch::Tensor& hidden_states, int64_t start, int64_t length) {
    if (!hidden_states.defined() || length <= 0) {
        return torch::Tensor();
    }
    RTP_LLM_CHECK_WITH_INFO(
        hidden_states.dim() == 2, "MTP hidden states must be 2-D, got dim=%ld", hidden_states.dim());
    RTP_LLM_CHECK_WITH_INFO(start >= 0 && start + length <= hidden_states.size(0),
                            "MTP hidden slice out of range: start=%ld, length=%ld, rows=%ld",
                            start,
                            length,
                            hidden_states.size(0));
    return hidden_states.narrow(0, start, length).clone();
}

torch::Tensor clonePrefillLastHiddenSlice(const torch::Tensor& hidden_states,
                                          int64_t              batch_idx_out,
                                          int64_t              token_offset,
                                          int64_t              token_size,
                                          int64_t              total_batch_size_out) {
    if (!hidden_states.defined() || hidden_states.numel() == 0) {
        return torch::Tensor();
    }
    const bool compact_last_hidden = hidden_states.dim() == 2 && hidden_states.size(0) == total_batch_size_out;
    const auto start               = compact_last_hidden ? batch_idx_out : token_offset + token_size - 1;
    return cloneHiddenSlice(hidden_states, start, 1);
}

}  // namespace

int64_t maxMtpActiveContentTopLogprobs(const StreamGroups& stream_groups) {
    int64_t max_top_logprobs = 0;
    for (const auto& stream : stream_groups.allStreams()) {
        if (stream->shouldComputeLogprobs()) {
            max_top_logprobs =
                std::max<int64_t>(max_top_logprobs, std::max<int64_t>(stream->generateConfig()->top_logprobs, 0));
        }
    }
    return max_top_logprobs;
}

bool shouldFinalizeMtpTargetLogprobsEarly(bool stream_async_enabled, const MtpTargetLogprobs& target_logprobs) {
    return stream_async_enabled && target_logprobs.retainsFullLmHeadStorage();
}

namespace {

// Fallback-hit counters. Each counter is incremented when a hot-path
// gather/prepare function falls through to the legacy CPU/GPU mixed path.
// The counters are read by the rate-limited log emitter below; production
// monitoring should prefer the kmonitor metric `executor.mtp.async_fallback.reason` once it is wired, but this
// in-process counter provides immediate visibility today without requiring a metrics-schema change.
std::atomic<uint64_t> g_mtp_device_state_fallback_count{0};
std::atomic<uint64_t> g_mtp_device_state_success_count{0};

struct CachedMtpDeviceInputFlag {
    bool        on;
    std::string value;
};

const CachedMtpDeviceInputFlag kUseMtpDeviceInput = []() {
    const char* env = std::getenv("RTP_LLM_DEVICE_INPUT");
    bool        on  = env != nullptr && std::string(env) == "1";
    return CachedMtpDeviceInputFlag{on, env ? env : "(unset)"};
}();

// Rate-limited log emitter — first 5 fallbacks logged in full, then every
// 1000th hit. Avoids drowning the log when a config keeps hitting the
// fallback path. Returns true when the caller should emit the log line.
bool shouldLogFallback(uint64_t count) {
    if (count <= 5) {
        return true;
    }
    return count % 1000 == 0;
}

bool useMtpDeviceInput() {
    static const bool logged = []() {
        RTP_LLM_LOG_INFO("[mtp-device-input] RTP_LLM_DEVICE_INPUT=%s -> processor enabled=%d",
                         kUseMtpDeviceInput.value.c_str(),
                         static_cast<int>(kUseMtpDeviceInput.on));
        return true;
    }();
    (void)logged;
    return kUseMtpDeviceInput.on;
}

torch::Tensor emptyInt32OnPreferredDevice(std::initializer_list<int64_t> shape) {
    auto options = torch::TensorOptions().dtype(torch::kInt32).device(useMtpDeviceInput() ? torch::kCUDA : torch::kCPU);
    if (!useMtpDeviceInput()) {
        options = options.pinned_memory(true);
    }
    return torch::empty(shape, options);
}

torch::TensorOptions cudaInt32Options() {
    return torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
}

torch::Tensor emptyInt32OnCuda(std::initializer_list<int64_t> shape) {
    return torch::empty(shape, cudaInt32Options());
}

torch::Tensor fullInt32OnCuda(std::initializer_list<int64_t> shape, int64_t value) {
    return torch::full(shape, value, cudaInt32Options());
}

torch::Tensor toCudaInt32(const torch::Tensor& tensor, TensorHolder& host_holder) {
    if (!tensor.defined()) {
        return tensor;
    }
    if (tensor.is_cuda() && tensor.scalar_type() == torch::kInt32) {
        return tensor;
    }
    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), cudaInt32Options());
    }
    host_holder.hold_host(tensor);
    return tensor.to(cudaInt32Options(), /*non_blocking=*/true);
}

torch::Tensor lastColumnAsFlat(const torch::Tensor& tensor) {
    const int64_t last_col = tensor.size(-1) - 1;
    return tensor.select(-1, last_col).reshape({-1});
}

torch::Tensor columnAsFlat(const torch::Tensor& tensor, int64_t col) {
    if (!tensor.defined() || tensor.numel() == 0 || tensor.dim() == 0) {
        return torch::Tensor();
    }
    const int64_t dim = tensor.dim() - 1;
    if (col < 0) {
        col += tensor.size(dim);
    }
    if (col < 0 || col >= tensor.size(dim)) {
        return torch::Tensor();
    }
    return tensor.select(dim, col).reshape({-1});
}

torch::Tensor pickOneStepTargetLastToken(const GenerateStreamPtr& stream) {
    const auto& accept_tokens = stream->getAcceptTokensGpu();
    const auto& accept_len    = stream->getAcceptLenGpu();
    if (accept_tokens.defined() && accept_tokens.is_cuda() && accept_len.defined() && accept_len.is_cuda()) {
        auto idx_t = (accept_len - 1).to(torch::kLong);
        return accept_tokens.squeeze(0).index_select(/*dim=*/0, idx_t);
    }

    auto sp_output_buffer = stream->getSPOutputBuffer();
    if (!sp_output_buffer) {
        return torch::Tensor();
    }
    if (sp_output_buffer->target_token_gpu.defined() && sp_output_buffer->target_token_gpu.is_cuda()) {
        return lastColumnAsFlat(sp_output_buffer->target_token_gpu);
    }
    return columnAsFlat(sp_output_buffer->tokens, 0);
}

torch::Tensor pickOneStepDraftToken(const GenerateStreamPtr& stream) {
    const auto& state_propose = stream->getProposeTokensGpu();
    if (state_propose.defined()) {
        return lastColumnAsFlat(state_propose);
    }

    auto sp_output_buffer = stream->getSPOutputBuffer();
    if (!sp_output_buffer) {
        return torch::Tensor();
    }
    if (sp_output_buffer->propose_tokens_gpu.defined()) {
        return lastColumnAsFlat(sp_output_buffer->propose_tokens_gpu);
    }
    return columnAsFlat(sp_output_buffer->tokens, 1);
}

torch::Tensor makeCudaInt32Range(int64_t end) {
    return torch::arange(0, end, cudaInt32Options());
}

torch::Tensor committedLenToDraftDecodePosition(const torch::Tensor& committed_len, TensorHolder& host_holder) {
    return toCudaInt32(committed_len, host_holder);
}

torch::Tensor normalDecodePositionToDraftDecodePosition(const torch::Tensor& normal_decode_position,
                                                        TensorHolder&        host_holder) {
    auto position = toCudaInt32(normal_decode_position, host_holder);
    if (!position.defined() || position.numel() == 0) {
        return position;
    }
    return (position + 1).to(torch::kInt32);
}

void setVerifyPairInputs(GptModelInputs& model_input,
                         torch::Tensor   combo_tokens,
                         size_t          batch_size,
                         size_t          score_len,
                         TensorHolder&   host_holder) {
    model_input.combo_tokens       = std::move(combo_tokens);
    model_input.sequence_lengths   = emptyInt32OnCuda({0});
    model_input.last_hidden_states = torch::Tensor();
    model_input.prefix_lengths     = toCudaInt32(model_input.prefix_lengths, host_holder).contiguous();
    model_input.input_lengths      = fullInt32OnCuda({static_cast<int64_t>(batch_size)}, score_len);
    model_input.lm_output_indexes  = makeCudaInt32Range(static_cast<int64_t>(batch_size * score_len));
}

torch::Tensor interleaveTokenPairs(const torch::Tensor& first, const torch::Tensor& second) {
    return torch::stack({first, second}, /*dim=*/1).reshape({-1});
}

void copyScoreSamplerTokenIds(torch::Tensor&       token_ids,
                              const torch::Tensor& complete_token_ids,
                              int64_t              batch_idx,
                              int64_t              score_len,
                              int64_t              seq_len) {
    if (score_len <= 0 || seq_len <= 0) {
        return;
    }
    auto dst = token_ids.narrow(0, batch_idx, score_len).narrow(1, 0, seq_len);
    auto src = complete_token_ids.narrow(0, 0, 1).narrow(1, 0, seq_len).expand({score_len, seq_len});
    dst.copy_(src);
}

const char* missingMtpStateReason(const GenerateStreamPtr& stream) {
    if (!stream->getAcceptTokensGpu().defined()) {
        return "accept_tokens_gpu_missing";
    }
    if (!stream->getAcceptLenGpu().defined()) {
        return "accept_len_gpu_missing";
    }
    if (!stream->getProposeTokensGpu().defined()) {
        return "propose_tokens_gpu_missing";
    }
    if (!stream->getNextSeqLenGpu().defined()) {
        return "next_seq_len_gpu_missing";
    }
    return nullptr;
}

void logMtpStateFallback(const GenerateStreamPtr& stream, const char* reason) {
    const uint64_t count = g_mtp_device_state_fallback_count.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!shouldLogFallback(count)) {
        return;
    }
    const auto& mtp_state        = stream->getMtpAsyncDeviceState();
    auto        sp_output_buffer = stream->getSPOutputBuffer();
    RTP_LLM_LOG_INFO("[mtp-async-fallback] reason=%s stream=%ld epoch=%lu fallback_count=%lu success_count=%lu "
                     "tensors_holder_size=%zu seq_len=%d",
                     reason,
                     stream->streamId(),
                     mtp_state.epoch,
                     count,
                     g_mtp_device_state_success_count.load(std::memory_order_relaxed),
                     sp_output_buffer ? sp_output_buffer->tensors_holder.size() : 0,
                     stream->seqLength());
}

bool collectMtpStateProposeSlices(const std::list<GenerateStreamPtr>& streams,
                                  std::vector<torch::Tensor>&         propose_slices,
                                  std::vector<torch::Tensor>*         next_seq_lengths = nullptr) {
    propose_slices.clear();
    if (next_seq_lengths) {
        next_seq_lengths->clear();
    }
    for (const auto& stream : streams) {
        torch::Tensor gpu_t = stream->getProposeTokensGpu();
        if (!gpu_t.defined() || !gpu_t.is_cuda()) {
            auto sp_output_buffer = stream->getSPOutputBuffer();
            if (sp_output_buffer && sp_output_buffer->propose_tokens_gpu.defined()
                && sp_output_buffer->propose_tokens_gpu.is_cuda()) {
                gpu_t = sp_output_buffer->propose_tokens_gpu;
            } else {
                logMtpStateFallback(stream, "propose_tokens_gpu_missing");
                return false;
            }
        }
        propose_slices.push_back(lastColumnAsFlat(gpu_t));
        if (next_seq_lengths) {
            torch::Tensor next_seq_len = stream->getNextSeqLenGpu();
            if (next_seq_len.defined() && next_seq_len.is_cuda()) {
                next_seq_lengths->push_back(std::move(next_seq_len));
            }
        }
    }
    return true;
}

bool collectLegacyProposeSlices(const std::list<GenerateStreamPtr>& streams,
                                std::vector<torch::Tensor>&         propose_slices) {
    propose_slices.clear();
    for (const auto& stream : streams) {
        auto sp_output_buffer = stream->getSPOutputBuffer();
        if (!sp_output_buffer) {
            return false;
        }
        const auto& gpu_t = sp_output_buffer->propose_tokens_gpu;
        if (!gpu_t.defined() || !gpu_t.is_cuda()) {
            return false;
        }
        propose_slices.push_back(lastColumnAsFlat(gpu_t));
    }
    return true;
}

// Negative keeps the legacy GPU path forced on. Set this to a positive batch
// threshold if small-batch launch overhead needs to be avoided again.
static constexpr int64_t kMinBatchForLegacyGpuProposeTokens = -1;

bool legacyGpuProposePathEnabled(size_t batch_size) {
    return kMinBatchForLegacyGpuProposeTokens < 0
           || static_cast<int64_t>(batch_size) >= kMinBatchForLegacyGpuProposeTokens;
}

struct CompactMtpTargetLogprobs {
    torch::Tensor token_logprobs;
    torch::Tensor top_logprob_token_ids;
    torch::Tensor top_logprobs;
};

using MtpLogprobField = torch::Tensor StreamSpecUpdateInfo::*;

struct PackedMtpCpuField {
    torch::Tensor                     host_storage;
    std::vector<int64_t>              offsets;
    std::vector<std::vector<int64_t>> shapes;
};

PackedMtpCpuField
stageMtpFieldToPinnedCpu(std::vector<StreamSpecUpdateInfo>& update_infos, MtpLogprobField field, bool& need_sync) {
    PackedMtpCpuField packed;
    packed.offsets.assign(update_infos.size(), -1);
    packed.shapes.resize(update_infos.size());

    bool                       has_cuda = false;
    bool                       has_cpu  = false;
    int64_t                    offset   = 0;
    std::vector<torch::Tensor> flattened;
    flattened.reserve(update_infos.size());
    for (size_t i = 0; i < update_infos.size(); ++i) {
        auto& tensor = update_infos[i].*field;
        if (!tensor.defined()) {
            continue;
        }
        has_cuda          = has_cuda || tensor.is_cuda();
        has_cpu           = has_cpu || !tensor.is_cuda();
        packed.offsets[i] = offset;
        packed.shapes[i]  = std::vector<int64_t>(tensor.sizes().begin(), tensor.sizes().end());
        offset += tensor.numel();
        flattened.push_back(tensor.reshape({-1}));
    }

    RTP_LLM_CHECK_WITH_INFO(!(has_cuda && has_cpu), "MTP logprob payload must not mix CPU and CUDA tensors");
    if (!has_cuda) {
        for (auto& update_info : update_infos) {
            auto& tensor = update_info.*field;
            if (tensor.defined()) {
                tensor = tensor.contiguous();
            }
        }
        return packed;
    }

    RTP_LLM_CHECK(!flattened.empty());
    auto device_storage = torch::cat(flattened, /*dim=*/0).contiguous();
    packed.host_storage = torch::empty({offset},
                                       torch::TensorOptions()
                                           .dtype(device_storage.scalar_type())
                                           .device(torch::kCPU)
                                           .pinned_memory(true)
                                           .requires_grad(false));
    if (offset > 0) {
        packed.host_storage.copy_(device_storage, /*non_blocking=*/true);
        need_sync = true;
    }
    return packed;
}

void publishMtpCpuField(std::vector<StreamSpecUpdateInfo>& update_infos,
                        MtpLogprobField                    field,
                        const PackedMtpCpuField&           packed) {
    if (!packed.host_storage.defined()) {
        return;
    }
    for (size_t i = 0; i < update_infos.size(); ++i) {
        if (packed.offsets[i] < 0) {
            continue;
        }
        int64_t numel = 1;
        for (const auto dim : packed.shapes[i]) {
            numel *= dim;
        }
        update_infos[i].*field = packed.host_storage.narrow(0, packed.offsets[i], numel).view(packed.shapes[i]);
        RTP_LLM_CHECK((update_infos[i].*field).is_contiguous());
        RTP_LLM_CHECK(!(update_infos[i].*field).is_cuda());
    }
}

void stageMtpLogprobsToCpu(std::vector<StreamSpecUpdateInfo>& update_infos) {
    bool need_sync      = false;
    auto token_logprobs = stageMtpFieldToPinnedCpu(update_infos, &StreamSpecUpdateInfo::token_logprobs, need_sync);
    auto top_token_ids =
        stageMtpFieldToPinnedCpu(update_infos, &StreamSpecUpdateInfo::top_logprob_token_ids, need_sync);
    auto top_logprobs = stageMtpFieldToPinnedCpu(update_infos, &StreamSpecUpdateInfo::top_logprobs, need_sync);

    if (need_sync) {
        // All three compact batch copies were enqueued on this dispatch stream;
        // one wait makes every pinned host view safe for GenerateStream update.
        cuda_graph::graphGetCurrentStream().synchronize();
    }
    publishMtpCpuField(update_infos, &StreamSpecUpdateInfo::token_logprobs, token_logprobs);
    publishMtpCpuField(update_infos, &StreamSpecUpdateInfo::top_logprob_token_ids, top_token_ids);
    publishMtpCpuField(update_infos, &StreamSpecUpdateInfo::top_logprobs, top_logprobs);
}

CompactMtpTargetLogprobs gatherMtpTargetLogprobs(const GenerateStreamPtr& stream,
                                                 const MtpTargetLogprobs& target_logprobs,
                                                 int64_t                  target_row_offset,
                                                 int64_t                  batch_size,
                                                 int64_t                  token_count,
                                                 const torch::Tensor&     emitted_token_ids) {
    if (!stream->generateConfig()->return_logprobs || token_count == 0) {
        return {};
    }

    RTP_LLM_CHECK_WITH_INFO(target_logprobs.defined(),
                            "MTP target logprobs were requested but no target statistics were captured");
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.finalized(),
                            "MTP target logprobs must be batch-finalized before stream dispatch");
    RTP_LLM_CHECK(target_logprobs.token_logprobs.dim() == 1);
    RTP_LLM_CHECK(target_logprobs.top_logprob_token_ids.defined());
    RTP_LLM_CHECK(target_logprobs.top_logprobs.defined());
    RTP_LLM_CHECK(emitted_token_ids.dim() == 2);
    RTP_LLM_CHECK(emitted_token_ids.size(0) == batch_size);
    RTP_LLM_CHECK(emitted_token_ids.size(1) == token_count);

    const int64_t row_count = batch_size * token_count;
    RTP_LLM_CHECK(target_row_offset >= 0);
    RTP_LLM_CHECK(target_row_offset + row_count <= target_logprobs.token_logprobs.size(0));
    RTP_LLM_CHECK(target_logprobs.top_logprob_token_ids.size(0) == target_logprobs.token_logprobs.size(0));
    RTP_LLM_CHECK(target_logprobs.top_logprobs.size(0) == target_logprobs.token_logprobs.size(0));

    CompactMtpTargetLogprobs compact;
    compact.token_logprobs =
        target_logprobs.token_logprobs.narrow(0, target_row_offset, row_count).reshape({batch_size, token_count});

    const int64_t max_top_logprobs = target_logprobs.maxTopLogprobs();
    const int64_t requested_top_logprobs =
        std::min<int64_t>(std::max<int64_t>(stream->generateConfig()->top_logprobs, 0), max_top_logprobs);
    compact.top_logprob_token_ids = target_logprobs.top_logprob_token_ids.narrow(0, target_row_offset, row_count)
                                        .reshape({batch_size, token_count, max_top_logprobs})
                                        .narrow(2, 0, requested_top_logprobs);
    compact.top_logprobs = target_logprobs.top_logprobs.narrow(0, target_row_offset, row_count)
                               .reshape({batch_size, token_count, max_top_logprobs})
                               .narrow(2, 0, requested_top_logprobs);
    return compact;
}

struct AcceptedMtpLogprobSelection {
    std::vector<int64_t> rows;
    int64_t              max_top_logprobs = 0;
};

AcceptedMtpLogprobSelection collectAcceptedMtpLogprobRows(const StreamGroups&  stream_groups,
                                                          const torch::Tensor& accept_len_cpu,
                                                          const torch::Tensor& accept_tokens_cpu,
                                                          int64_t              positions_per_batch,
                                                          int64_t              captured_row_count) {
    RTP_LLM_CHECK(accept_len_cpu.defined());
    RTP_LLM_CHECK(!accept_len_cpu.is_cuda());
    RTP_LLM_CHECK(accept_len_cpu.dim() == 1);
    RTP_LLM_CHECK(accept_tokens_cpu.defined());
    RTP_LLM_CHECK(!accept_tokens_cpu.is_cuda());
    RTP_LLM_CHECK(accept_tokens_cpu.dim() == 2);
    RTP_LLM_CHECK(accept_tokens_cpu.size(0) == accept_len_cpu.size(0));
    RTP_LLM_CHECK(accept_tokens_cpu.size(1) >= positions_per_batch);
    RTP_LLM_CHECK(positions_per_batch > 0);

    auto                        accept_len_i32 = accept_len_cpu.to(torch::kInt32).contiguous();
    AcceptedMtpLogprobSelection selection;
    int64_t                     batch_offset = 0;
    for (const auto& stream : stream_groups.allStreams()) {
        const int64_t next_batch_size = stream->nextBatchSize();
        for (int64_t batch_idx = 0; batch_idx < next_batch_size; ++batch_idx) {
            const int64_t global_batch_idx = batch_offset + batch_idx;
            RTP_LLM_CHECK(global_batch_idx < accept_len_i32.size(0));
            const int64_t accepted = accept_len_i32.data_ptr<int32_t>()[global_batch_idx];
            RTP_LLM_CHECK_WITH_INFO(accepted > 0 && accepted <= positions_per_batch,
                                    "MTP accepted length %ld must be in [1, %ld] for batch row %ld",
                                    accepted,
                                    positions_per_batch,
                                    global_batch_idx);
            if (stream->generateConfig()->return_logprobs) {
                RTP_LLM_CHECK_WITH_INFO(next_batch_size == 1,
                                        "MTP content-only logprobs require single-sequence streams");
                auto          candidate_tokens = accept_tokens_cpu.narrow(0, global_batch_idx, 1);
                const int64_t content_offset   = stream->logprobsContentOffset(candidate_tokens, accepted);
                RTP_LLM_CHECK_WITH_INFO(content_offset >= 0 && content_offset <= accepted,
                                        "invalid MTP content logprob offset %ld for accepted length %ld",
                                        content_offset,
                                        accepted);
                const int64_t row_begin = global_batch_idx * positions_per_batch;
                for (int64_t position = content_offset; position < accepted; ++position) {
                    selection.rows.push_back(row_begin + position);
                }
                if (content_offset < accepted) {
                    selection.max_top_logprobs = std::max<int64_t>(
                        selection.max_top_logprobs, std::max<int64_t>(stream->generateConfig()->top_logprobs, 0));
                }
            }
        }
        batch_offset += next_batch_size;
    }
    RTP_LLM_CHECK(batch_offset == accept_len_i32.size(0));
    RTP_LLM_CHECK(batch_offset * positions_per_batch == captured_row_count);
    return selection;
}

}  // namespace

absl::Status MtpBatchStreamProcessor::dispatchPrefill(const StreamGroups& stream_groups,
                                                      const MergedOutput& prefill_output,
                                                      const MergedOutput& propose_output) const {
    return dispatchPrefill(stream_groups, prefill_output, propose_output, torch::Tensor(), {});
}

absl::Status MtpBatchStreamProcessor::dispatchPrefill(const StreamGroups&  stream_groups,
                                                      const MergedOutput&  prefill_output,
                                                      const MergedOutput&  propose_output,
                                                      const torch::Tensor& draft_last_hidden_states) const {
    return dispatchPrefill(stream_groups, prefill_output, propose_output, draft_last_hidden_states, {});
}

absl::Status MtpBatchStreamProcessor::dispatchPrefill(const StreamGroups&      stream_groups,
                                                      const MergedOutput&      prefill_output,
                                                      const MergedOutput&      propose_output,
                                                      const torch::Tensor&     draft_last_hidden_states,
                                                      const MtpTargetLogprobs& target_logprobs) const {
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);

    const size_t                      total_batch_size_out = stream_groups.totalSamplerBatchSizeOut();
    auto                              new_tokens_all = torch::empty({(int64_t)total_batch_size_out, 1}, torch::kInt32);
    std::vector<StreamSpecUpdateInfo> spec_update_infos;

    preparePrefillSpecUpdateInfo(stream_groups,
                                 prefill_output,
                                 propose_output,
                                 draft_last_hidden_states,
                                 target_logprobs,
                                 new_tokens_all,
                                 spec_update_infos);

    if (target_logprobs.defined()) {
        stageMtpLogprobsToCpu(spec_update_infos);
    }

    // we set propose token in extra loop to avoid cuda sync
    updateProposeTokens(stream_groups, propose_output, spec_update_infos);

    // update streams
    stream_groups.updateStreams(spec_update_infos);

    RTP_LLM_LOG_DEBUG("dispatch prefill done");
    return absl::OkStatus();
}

MtpDecodeDispatchSnapshot makeMtpDecodeDispatchSnapshot(const torch::Tensor& all_probs,
                                                        const torch::Tensor& last_hidden_states,
                                                        const torch::Tensor& accept_tokens,
                                                        const torch::Tensor& accepted_indices) {
    RTP_LLM_CHECK(accept_tokens.defined() && accept_tokens.is_cuda() && accept_tokens.dim() == 2);
    RTP_LLM_CHECK(
        accepted_indices.defined() && accepted_indices.dim() == 1 && accepted_indices.scalar_type() == torch::kInt64
        && accepted_indices.device() == accept_tokens.device() && accepted_indices.numel() == accept_tokens.size(0));
    MtpDecodeDispatchSnapshot snapshot;
    snapshot.all_probs          = all_probs;
    snapshot.last_hidden_states = last_hidden_states;
    snapshot.target_tokens      = accept_tokens.gather(1, accepted_indices.unsqueeze(1)).squeeze(1).to(torch::kInt32);
    snapshot.ready              = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    snapshot.ready->record(cuda_graph::graphGetCurrentStream());
    return snapshot;
}

absl::Status MtpBatchStreamProcessor::dispatchDecode(const StreamGroups&                          stream_groups,
                                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                                     const MergedOutput& draft_prefill_output) const {
    return dispatchDecode(stream_groups, spec_decode_output, draft_prefill_output, {});
}

absl::Status MtpBatchStreamProcessor::dispatchDecode(const StreamGroups&                          stream_groups,
                                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                                     const MergedOutput&                          draft_prefill_output,
                                                     MtpTargetLogprobs                            target_logprobs,
                                                     const MtpDecodeDispatchSnapshot*             snapshot) const {
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);

    std::vector<StreamSpecUpdateInfo> spec_update_infos;

    prepareDecodeSpecUpdateInfo(
        stream_groups, spec_decode_output, draft_prefill_output, target_logprobs, spec_update_infos, snapshot);

    if (target_logprobs.defined()) {
        stageMtpLogprobsToCpu(spec_update_infos);
    }

    // to avoid cuda sync, we need to set propose token in extra loop
    updateProposeTokens(stream_groups, draft_prefill_output, spec_update_infos);

    stream_groups.updateStreams(spec_update_infos);

    RTP_LLM_LOG_DEBUG("dispatch decode done");
    return absl::OkStatus();
}

absl::StatusOr<GptModelInputs> MtpBatchStreamProcessor::gatherDecodeModelInput(const StreamGroups& stream_groups,
                                                                               TensorHolder&       host_holder) const {
    auto model_input = NormalBatchStreamProcessor::gatherModelInput(stream_groups, host_holder);

    RTP_LLM_CHECK(model_input.ok());

    if (propose_step_ == 1 || is_dspark_) {
        return model_input;
    }

    gatherHiddenStates(stream_groups, model_input.value());

    return model_input;
}

std::optional<GptModelInputs> MtpBatchStreamProcessor::tryGatherDecodeForwardInput(
    const std::list<GenerateStreamPtr>& streams, TensorHolder& host_holder, bool compact_point_mass) const {
    const auto& config = model_input_gatherer_config_;
    // Keep the existing supported model scope; other layouts use the barrier path.
    if (streams.empty() || config.is_multimodal || config.has_positional_encoding || config.use_opaque_kv_cache_store
        || config.mm_position_ids_style != PositionIdsStyle::DEFAULT || config.seq_size_per_block == 0
        || config.kv_cache_group_nums != 1 || config.kv_cache_group_types.size() != 1
        || config.kv_cache_group_types.front() != CacheGroupType::FULL) {
        return std::nullopt;
    }
    const auto& first_state = streams.front()->getMtpAsyncDeviceState();
    if (!first_state.next_seq_len_gpu.defined() || !first_state.next_seq_len_gpu.is_cuda()) {
        return std::nullopt;
    }
    const auto device     = first_state.next_seq_len_gpu.device();
    size_t     max_blocks = 0;
    for (const auto& stream : streams) {
        if (stream->isFakeStream() || stream->hasNumBeams() || stream->maxBatchSize() != 1
            || !stream->adapterName().empty() || !stream->generateConfig()->adapter_names.empty()
            || stream->kvCache().batchSize() != 1 || stream->kvCache().groupNums() != 1
            || !stream->streamCacheResource().getKVBlockUpdateMapping().empty()) {
            return std::nullopt;
        }
        const auto& state = stream->getMtpAsyncDeviceState();
        const auto  valid = [&device](const torch::Tensor& t) {
            return t.defined() && t.device() == device && t.numel() > 0;
        };
        const auto    blocks   = stream->kvCache().blocksNum(0, 0);
        const int64_t required = static_cast<int64_t>(state.next_real_seq_len) + propose_step_ + 1;
        if (state.next_real_seq_len < 0 || required > static_cast<int64_t>(blocks * config.seq_size_per_block)
            || required > static_cast<int64_t>(stream->maxSeqLen()) || !valid(state.accept_len_gpu)
            || state.accept_len_gpu.numel() != 1 || !valid(state.next_seq_len_gpu)
            || state.next_seq_len_gpu.numel() != 1 || !valid(state.accept_tokens_gpu)
            || state.accept_tokens_gpu.dim() != 2 || state.accept_tokens_gpu.size(0) != 1
            || state.accept_tokens_gpu.size(1) < (is_dspark_ ? 1 : propose_step_ + 1)
            // RPC initialization publishes [1]; decode dispatch publishes [1, N].
            // Both represent one request and lastColumnAsFlat handles either.
            || (!is_dspark_
                && (!valid(state.propose_tokens_gpu)
                    || !((state.propose_tokens_gpu.dim() == 1 && state.propose_tokens_gpu.numel() == 1)
                         || (state.propose_tokens_gpu.dim() == 2 && state.propose_tokens_gpu.size(0) == 1))
                    || (!compact_point_mass && !valid(state.draft_all_probs_gpu))
                    || (propose_step_ > 1
                        && (!valid(state.last_hidden_states_gpu) || state.last_hidden_states_gpu.dim() != 2
                            || state.last_hidden_states_gpu.size(0) != 1))))) {
            return std::nullopt;
        }
        if (stream->kvCache().kernelBlocks(0, 0).size() > blocks * config.kernel_blocks_per_kv_block) {
            return std::nullopt;
        }
        max_blocks = std::max(max_blocks, static_cast<size_t>(blocks));
    }

    // Gather current request order, including newly admitted requests. Claims
    // protect FULL KV allocation; scheduler changes occur on this same thread.
    const int64_t batch   = streams.size();
    const auto    pinned  = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    auto          lengths = torch::empty({batch}, pinned);
    auto          blocks  = torch::zeros({1, batch, static_cast<int64_t>(max_blocks)}, pinned);
    auto          kernel_blocks =
        torch::zeros({1, batch, static_cast<int64_t>(max_blocks * config.kernel_blocks_per_kv_block)}, pinned);
    GptModelInputs model_input;
    int64_t        row = 0;
    for (const auto& stream : streams) {
        lengths.data_ptr<int32_t>()[row] = stream->inputLength();
        const auto& ids                  = stream->kvCache().blocks(0, 0);
        const auto& kernel_ids           = stream->kvCache().kernelBlocks(0, 0);
        std::copy(ids.begin(), ids.end(), blocks.data_ptr<int32_t>() + row * max_blocks);
        std::copy(kernel_ids.begin(),
                  kernel_ids.end(),
                  kernel_blocks.data_ptr<int32_t>() + row * max_blocks * config.kernel_blocks_per_kv_block);
        model_input.trace_ids.push_back(stream->traceId());
        model_input.need_all_logits |= stream->calculateLoss();
        model_input.need_all_hidden_states |= stream->needReturnHiddenStates();
        ++row;
    }
    model_input.input_lengths = toCudaInt32(lengths, host_holder);
    // Match the normal gather: keep physical block IDs on host so attention
    // input preparation does not copy them back from CUDA and wait for forward.
    model_input.kv_cache_block_id        = blocks;
    model_input.kv_cache_kernel_block_id = toCudaInt32(kernel_blocks, host_holder);
    model_input.kv_cache_layer_to_group  = torch::zeros({static_cast<int64_t>(config.num_layers)},
                                                       torch::TensorOptions().dtype(torch::kInt32).device(device));
    model_input.kv_cache_group_types     = torch::full(
        {1}, static_cast<int32_t>(CacheGroupType::FULL), torch::TensorOptions().dtype(torch::kInt32).device(device));
    model_input.kv_block_stride_bytes     = config.block_stride_bytes;
    model_input.kv_scale_stride_bytes     = config.scale_stride_bytes;
    model_input.seq_size_per_block        = config.seq_size_per_block;
    model_input.kernel_seq_size_per_block = config.kernel_seq_size_per_block;
    model_input.decode_entrance           = config.decode_entrance;
    if (is_dspark_) {
        std::vector<torch::Tensor> lengths;
        for (const auto& stream : streams) {
            lengths.push_back(stream->getNextSeqLenGpu().reshape({1}));
        }
        model_input.sequence_lengths = torch::cat(lengths).to(torch::kInt32) - 1;
        return model_input;
    }
    const StreamGroups groups(streams, /*mtp_forward_only=*/true);
    if (propose_step_ == 1) {
        if (!gatherMtpDecodeModelInputFromDeviceState(groups, model_input, host_holder)) {
            return std::nullopt;
        }
    } else {
        // Share the fused batch-state path and its device-only fallback with
        // barrier execution. Never read the asynchronously updated host mirror.
        prepareDecodeDraftModelInput(groups, model_input, host_holder);
        gatherHiddenStates(groups, model_input);
    }
    return model_input;
}

absl::StatusOr<SamplerInputs>
MtpBatchStreamProcessor::gatherSpecSamplerInput(const StreamGroups&                         stream_groups,
                                                const GptModelInputs&                       model_inputs,
                                                const GptModelOutputs&                      model_output,
                                                const SpecLogitsVerifyRunner::LaunchResult& spec_logits_result,
                                                bool compact_target_capable,
                                                const torch::Tensor& draft_token_ids,
                                                bool allow_deferred_sampling,
                                                bool allow_inplace_logits) const {
    RTP_LLM_PROFILE_SCOPE("mtp_batch_stream_processor.gather_spec_sampler_input");
    (void)model_inputs;
    RTP_LLM_CHECK(!stream_groups.empty());
    auto all_streams      = stream_groups.allStreams();
    bool return_all_probs = stream_groups.needReturnAllProbs();

    for (auto& stream : all_streams) {
        RTP_LLM_CHECK_WITH_INFO(stream->maxBatchSize() == 1, "stream tile num must be 1 in ScoreExecutor");
    }

    size_t score_len        = propose_step_ + 1;
    size_t total_batch_size = stream_groups.size() * score_len;

    const bool needs_draft_history =
        propose_step_ > 0 && std::any_of(all_streams.begin(), all_streams.end(), [](const auto& stream) {
            const auto& config = *stream->generateConfig();
            return config.do_sample
                   && (config.repetition_penalty != 1.0f || config.presence_penalty != 0.0f
                       || config.frequency_penalty != 0.0f || config.no_repeat_ngram_size.value_or(0) > 0);
        });
#if USING_CUDA
    const bool deferred_eligible = allow_deferred_sampling && supportsDeferredRejectionSampling()
                                   && model_output.logits.is_cuda()
                                   && model_output.logits.scalar_type() == torch::kFloat32;
#else
    const bool deferred_eligible = false;
#endif
    // The deferred verifier reads Target logits and draft IDs, but never the
    // target token-history matrix when no penalty, processor, or beam uses it.
    // Avoid copying O(batch * score_len * context_length) host token IDs.
    const bool skip_history = glm5_target_ && deferred_eligible && !needs_draft_history
                              && std::all_of(all_streams.begin(), all_streams.end(), [](const auto& stream) {
                                     const auto& config = *stream->generateConfig();
                                     return stream->currentNumBeams() == 1 && stream->nextNumBeams() == 1
                                            && stream->getAllLogitsProcessorPtr().empty()
                                            && config.repetition_penalty == 1.0f && config.presence_penalty == 0.0f
                                            && config.frequency_penalty == 0.0f
                                            && config.no_repeat_ngram_size.value_or(0) == 0;
                                 });
    const bool device_history = glm5_target_ && deferred_eligible && needs_draft_history
                                && std::all_of(all_streams.begin(), all_streams.end(), [](const auto& stream) {
                                       return stream->currentNumBeams() == 1 && stream->nextNumBeams() == 1
                                              && stream->getAllLogitsProcessorPtr().empty();
                                   });
    SamplerInputs sampler_inputs = allocateSamplerInputs(
        stream_groups,
        total_batch_size,
        total_batch_size,
        propose_step_,
        /*materialize_host_token_ids=*/!skip_history && !device_history);
    if (skip_history) {
        // The deferred verifier never reads history in this case. Keep the
        // sampler's [rows, width] tensor contract without allocating a
        // [rows, context_length] pinned buffer that will never be uploaded.
        sampler_inputs.token_ids = torch::zeros({static_cast<int64_t>(total_batch_size), 1}, torch::kInt32);
    }
    fillSamplerCommonInputs(sampler_inputs, all_streams, true, propose_step_);
    setLogitsProcessorInputs(sampler_inputs, all_streams, true);
    sampler_inputs.phase = LogitsProcessorPhase::MTP_VERIFY;
    if (spec_logits_result.has_active_processor) {
        sampler_inputs.spec_vocab_mask_gpu      = spec_logits_result.spec_vocab_mask_gpu;
        sampler_inputs.spec_cap_gpu             = spec_logits_result.spec_cap_gpu;
        sampler_inputs.spec_mask_ready_event    = spec_logits_result.ready_event;
        sampler_inputs.spec_mask_consumed_event = spec_logits_result.consumed_event;
        sampler_inputs.spec_applied_processors  = spec_logits_result.applied_processors;
        sampler_inputs.spec_propose_step        = propose_step_;
    }
    torch::Tensor suffix_positions;
    torch::Tensor source_rows;
    torch::Tensor history_host;
    torch::Tensor base_lengths_host;
    if (needs_draft_history) {
        RTP_LLM_CHECK_WITH_INFO(draft_token_ids.defined() && draft_token_ids.dim() == 2
                                    && draft_token_ids.size(0) == static_cast<int64_t>(stream_groups.size())
                                    && draft_token_ids.size(1) == static_cast<int64_t>(propose_step_),
                                "MTP history penalties require the current batch draft token IDs");
        if (device_history) {
            const auto pinned_i32 = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
            history_host = torch::empty({static_cast<int64_t>(stream_groups.size()),
                                         static_cast<int64_t>(sampler_inputs.step + 1)}, pinned_i32);
            base_lengths_host = torch::empty({static_cast<int64_t>(stream_groups.size())}, pinned_i32);
        } else {
            const auto pinned_i64 = torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true);
            suffix_positions = torch::empty(
                {static_cast<int64_t>(total_batch_size), static_cast<int64_t>(propose_step_)}, pinned_i64);
            source_rows = torch::empty({static_cast<int64_t>(total_batch_size)}, pinned_i64);
        }
    }
    int64_t batch_idx = 0;
    int64_t request_idx = 0;
    for (auto& stream : all_streams) {
        auto seq_len = static_cast<int64_t>(stream->seqLength());
        RTP_LLM_CHECK_WITH_INFO(seq_len + static_cast<int64_t>(propose_step_)
                                    <= static_cast<int64_t>(sampler_inputs.step + 1),
                                "MTP sampler history exceeds allocated width");

        if (device_history) {
            copyScoreSamplerTokenIds(history_host, stream->completeTokenIds(), request_idx, 1, seq_len);
            base_lengths_host.data_ptr<int32_t>()[request_idx] = static_cast<int32_t>(seq_len);
        } else if (!skip_history) {
            copyScoreSamplerTokenIds(sampler_inputs.token_ids,
                                     stream->completeTokenIds(),
                                     batch_idx,
                                     static_cast<int64_t>(score_len),
                                     seq_len);
        }
        for (int64_t position = 0; position < static_cast<int64_t>(score_len); ++position) {
            const int64_t row                                        = batch_idx + position;
            sampler_inputs.sequence_lengths.data_ptr<int32_t>()[row] = seq_len + position;
            if (needs_draft_history && !device_history) {
                source_rows.data_ptr<int64_t>()[row] = batch_idx / score_len;
                auto begin                           = suffix_positions.data_ptr<int64_t>() + row * propose_step_;
                std::iota(begin, begin + propose_step_, seq_len);
            }
        }
        batch_idx += static_cast<int64_t>(score_len);
        if (device_history) {
            RTP_LLM_LOG_DEBUG("stream [%s], sampler history = [%s]",
                              stream->streamLogTag().c_str(),
                              tensorDebugStringWithData<int32_t>(history_host.narrow(0, request_idx, 1)
                                                                     .narrow(1, 0, seq_len)).c_str());
        } else if (!skip_history) {
            RTP_LLM_LOG_DEBUG("stream [%s], sampler inputs token ids = [%s]",
                              stream->streamLogTag().c_str(),
                              tensorDebugStringWithData<int32_t>(sampler_inputs.token_ids).c_str());
        }
        ++request_idx;
    }

    if (device_history) {
#if USING_CUDA
        const auto main_stream = cuda_graph::graphGetCurrentStream();
        if (!sampler_input_copy_stream_ || sampler_input_copy_stream_->device_index() != main_stream.device_index()
            || *sampler_input_copy_stream_ == main_stream) {
            do {
                sampler_input_copy_stream_ = cuda_graph::graphGetStreamFromPool(false);
            } while (*sampler_input_copy_stream_ == main_stream);
        }
        const auto copy_stream = cuda_graph::toGraphStream(*sampler_input_copy_stream_);
        auto       copy_ready  = cuda_graph::makeGraphEvent();
        torch::Tensor history_gpu;
        torch::Tensor base_lengths_gpu;
        {
            cuda_graph::GraphStreamGuard guard(copy_stream);
            history_gpu      = history_host.to(model_output.logits.device(), /*non_blocking=*/true);
            base_lengths_gpu = base_lengths_host.to(model_output.logits.device(), /*non_blocking=*/true);
            copy_ready.record(copy_stream);
        }
        copy_ready.block(main_stream);
        history_gpu.record_stream(main_stream);
        base_lengths_gpu.record_stream(main_stream);
        auto draft_gpu = draft_token_ids.to(model_output.logits.device(), torch::kInt32, true).contiguous();
        const auto batch = static_cast<int64_t>(stream_groups.size());
        const auto rows  = static_cast<int64_t>(score_len);
        const auto width = static_cast<int64_t>(sampler_inputs.step + 1);
        auto matrix = torch::empty({batch, rows, width}, model_output.logits.options().dtype(torch::kInt32));
        invokeMtpSpecSamplerTokenMatrix(history_gpu,
                                        draft_gpu,
                                        base_lengths_gpu,
                                        matrix,
                                        static_cast<int64_t>(propose_step_),
                                        main_stream.stream());
        sampler_inputs.token_ids = matrix.view({static_cast<int64_t>(total_batch_size), width});
#else
        RTP_LLM_CHECK_WITH_INFO(false, "device sampler history requires CUDA");
#endif
    } else if (needs_draft_history) {
        auto device              = model_output.logits.device();
        auto drafts              = draft_token_ids.to(device, torch::kInt32, true);
        sampler_inputs.token_ids = sampler_inputs.token_ids.to(device, true);
        sampler_inputs.token_ids.scatter_(
            1, suffix_positions.to(device, true), drafts.index_select(0, source_rows.to(device, true)));
    }

    auto vocab_size           = (size_t)model_output.logits.size(1);
    sampler_inputs.vocab_size = vocab_size;
    sampler_inputs.defer_token_sampling = deferred_eligible;
    // The GLM5 deferred verifier has finished reading the LM-head output here.
    // Return-logprobs retains its raw view, so that case still needs isolation.
    sampler_inputs.logits = allow_inplace_logits && sampler_inputs.defer_token_sampling
                                    && !stream_groups.needReturnLogProbs() ?
                                model_output.logits :
                                model_output.logits.clone();
    // Use 1024 candidates only when the request leaves Top-K unrestricted.
    // Explicit request limits must keep their sampling semantics.
    // Set RTP_LLM_GLM5_AUTO_TOPK1024=0 to keep the original unrestricted policy.
    const char* auto_topk = std::getenv("RTP_LLM_GLM5_AUTO_TOPK1024");
    if (glm5_target_ && sampler_inputs.defer_token_sampling && vocab_size > 1024
        && (!auto_topk || std::strcmp(auto_topk, "0") != 0)) {
        auto* top_k = sampler_inputs.top_k.data_ptr<int32_t>();
        for (size_t row = 0; row < total_batch_size; ++row) {
            if (top_k[row] <= 0) {
                top_k[row] = 1024;
            }
        }
    }
    if (is_dspark_) {
        const bool mixed              = speculative::dsparkHasMixedSamplingParams(all_streams);
        const bool has_explicit_top_k = std::any_of(all_streams.begin(), all_streams.end(), [](const auto& stream) {
            return stream->generateConfig()->top_k > 0;
        });
        if (vocab_size > static_cast<size_t>(speculative::dsparkForceTopK()) && (mixed || !has_explicit_top_k)) {
            auto* top_k = sampler_inputs.top_k.data_ptr<int32_t>();
            for (size_t row = 0; row < total_batch_size; ++row) {
                top_k[row] = top_k[row] > 0 ? std::min(top_k[row], speculative::dsparkForceTopK()) :
                                              speculative::dsparkForceTopK();
            }
        }
    }
    sampler_inputs.allow_compact_target_probs =
        return_all_probs && compact_target_capable && !sampler_inputs.defer_token_sampling;
    sampler_inputs.skip_logits_probs_restore = true;
    if (return_all_probs && !compact_target_capable && !sampler_inputs.defer_token_sampling) {
        sampler_inputs.all_probs = torch::zeros({(int64_t)total_batch_size, (int64_t)vocab_size},
                                                torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    }
    if (sampler_inputs.defer_token_sampling) {
        int64_t row = 0;
        for (const auto& stream : all_streams) {
            const int64_t real_vocab = stream->vocabSize();
            if (real_vocab > 0 && real_vocab < sampler_inputs.logits.size(1)) {
                sampler_inputs.logits.narrow(0, row, score_len)
                    .narrow(1, real_vocab, sampler_inputs.logits.size(1) - real_vocab)
                    .fill_(-std::numeric_limits<float>::infinity());
            }
            row += score_len;
        }
    }

    // TODO(async): debug formatting is CPU-only. Keep the .cpu() explicit
    // and do not route this through the model-input fast path.
    RTP_LLM_LOG_DEBUG("sampler inputs logits [%s]",
                      tensorDebugStringWithData<float>(sampler_inputs.logits.cpu(), 10).c_str());

    RTP_LLM_LOG_DEBUG("gatherSamplerInput done");
    return std::move(sampler_inputs);
}

void MtpBatchStreamProcessor::updateProposeTokens(const StreamGroups&                stream_groups,
                                                  const MergedOutput&                draft_prefill_output,
                                                  std::vector<StreamSpecUpdateInfo>& spec_update_infos) const {
    // Prefer per-stream GPU slices and avoid D2H/CPU loops.
    // The legacy draft_token int stays -1 unless CPU/PD-disagg still needs it.
    const auto& propose_token_ids = draft_prefill_output.sampler_output.token_ids;
    if (!propose_token_ids.defined()) {
        return;
    }

    const bool         on_gpu       = propose_token_ids.is_cuda();
    const int          token_stride = propose_token_ids.size(1);
    const torch::Dtype dtype        = propose_token_ids.scalar_type();

    // TODO(async): lazy CPU mirror is only built when at least one stream
    // needs the legacy int draft_token. Remove after downstream paths consume
    // draft_token_gpu exclusively.
    torch::Tensor propose_token_ids_h;
    auto          ensure_cpu_mirror = [&]() -> const torch::Tensor& {
        if (!propose_token_ids_h.defined()) {
            propose_token_ids_h = on_gpu ? propose_token_ids.cpu() : propose_token_ids;
        }
        return propose_token_ids_h;
    };

    int batch_idx_in  = 0;
    int batch_idx_out = 0;
    int stream_idx    = 0;

    for (auto& stream : stream_groups.allStreams()) {
        auto cur_batch_size  = stream->currentBatchSize();
        auto next_batch_size = stream->nextBatchSize();

        // GPU slice for next-step propose tokens: [next_batch_size, token_stride].
        // Readers select the last column for one-step decode, or the full row
        // when propose_step > 1.
        if (on_gpu && next_batch_size > 0) {
            spec_update_infos[stream_idx].draft_token_gpu = propose_token_ids.narrow(0, batch_idx_out, next_batch_size);
        }

        // Fill legacy int only when the tensor is CPU or PD-disagg needs the
        // gRPC-visible vector. PDFUSION consumes draft_token_gpu and keeps this
        // at -1, so ensure_cpu_mirror() stays lazy.
        const bool need_cpu_int = !on_gpu || stream->queryPdSep();
        if (need_cpu_int) {
            const auto& cpu_ids = ensure_cpu_mirror();
            int         propose_token =
                (dtype == torch::kLong) ?
                            static_cast<int>(cpu_ids.data_ptr<int64_t>()[batch_idx_out * token_stride + token_stride - 1]) :
                            cpu_ids.data_ptr<int32_t>()[batch_idx_out * token_stride + token_stride - 1];
            spec_update_infos[stream_idx].draft_token = propose_token;
        } else {
            spec_update_infos[stream_idx].draft_token = -1;
        }

        batch_idx_in += cur_batch_size;
        batch_idx_out += next_batch_size;
        stream_idx++;
    }
}

void MtpBatchStreamProcessor::prepareDecodeDraftModelInput(const StreamGroups& stream_groups,
                                                           GptModelInputs&     model_input,
                                                           TensorHolder&       host_holder) const {
    const size_t batch_size = stream_groups.size();
    if (batch_size == 0) {
        model_input.combo_tokens      = emptyInt32OnCuda({0});
        model_input.input_lengths     = emptyInt32OnCuda({0});
        model_input.sequence_lengths  = emptyInt32OnCuda({0});
        model_input.prefix_lengths    = emptyInt32OnCuda({0});
        model_input.lm_output_indexes = emptyInt32OnCuda({0});
        return;
    }

#if USING_CUDA
    if (mtpFusionEnabled()) {
        std::vector<MtpNextInputRow> rows;
        rows.reserve(batch_size);
        torch::TensorOptions options;
        bool                 supported = true;
        for (const auto& stream : stream_groups.allStreams()) {
            const auto& state = stream->getMtpAsyncDeviceState();
            const auto& batch = state.batch;
            if (!batch || state.batch_row < 0) {
                supported = false;
                break;
            }
            const auto& lengths   = batch->next_lengths;
            const auto& proposals = batch->propose_tokens;
            if (!lengths.defined() || !proposals.defined() || !lengths.is_cuda() || !proposals.is_cuda()
                || lengths.scalar_type() != torch::kInt32 || proposals.scalar_type() != torch::kInt32
                || !lengths.is_contiguous() || !proposals.is_contiguous() || lengths.dim() != 1 || proposals.dim() != 2
                || proposals.size(1) <= 0 || state.batch_row >= lengths.size(0) || state.batch_row >= proposals.size(0)
                || proposals.device() != lengths.device() || (!rows.empty() && lengths.device() != options.device())) {
                supported = false;
                break;
            }
            options = lengths.options();
            rows.push_back({proposals.data_ptr<int32_t>() + (state.batch_row + 1) * proposals.size(1) - 1,
                            lengths.data_ptr<int32_t>() + state.batch_row});
        }
        torch::Tensor packed;
        if (supported && tryMtpPrepareNextInputs(rows, options, packed, cuda_graph::graphGetCurrentStream().stream())) {
            model_input.combo_tokens      = packed.select(0, 0);
            model_input.sequence_lengths  = packed.select(0, 1);
            model_input.prefix_lengths    = packed.select(0, 2);
            model_input.lm_output_indexes = packed.select(0, 3);
            // Preserve input_lengths from the scheduler; do not assume every
            // caller uses the same empty/decode convention.
            model_input.input_lengths = toCudaInt32(model_input.input_lengths, host_holder);
            return;
        }
    }
#endif

    // Fast path: consume next-step propose tokens published by dispatchDecodeAsync.
    {
        const auto                 all_streams = stream_groups.allStreams();
        std::vector<torch::Tensor> propose_slices_gpu;
        std::vector<torch::Tensor> sequence_lengths_gpu;
        propose_slices_gpu.reserve(batch_size);
        sequence_lengths_gpu.reserve(batch_size);
        if (!all_streams.empty()
            && collectMtpStateProposeSlices(all_streams, propose_slices_gpu, &sequence_lengths_gpu)) {
            auto combo_tokens_gpu         = torch::cat(propose_slices_gpu, 0).to(torch::kInt32);
            model_input.combo_tokens      = std::move(combo_tokens_gpu);
            model_input.lm_output_indexes = makeCudaInt32Range(model_input.combo_tokens.numel());
            if (sequence_lengths_gpu.size() == batch_size) {
                // The propose token is for the next uncommitted position. The
                // published next_seq_len_gpu includes the target token carried
                // by the stream. The draft consumes the following position,
                // while target verification must first write that carried token.
                // Keep both positions explicitly; reusing the draft position as
                // the target prefix skips one target-KV row and later reads stale
                // cache memory from that row.
                auto committed_len           = torch::cat(sequence_lengths_gpu, 0);
                model_input.sequence_lengths = committedLenToDraftDecodePosition(committed_len, host_holder);
                model_input.prefix_lengths   = (model_input.sequence_lengths - 1).to(torch::kInt32);
            } else if (model_input.sequence_lengths.defined()) {
                auto target_prefix_lengths = toCudaInt32(model_input.sequence_lengths, host_holder);
                model_input.prefix_lengths = target_prefix_lengths;
                model_input.sequence_lengths =
                    normalDecodePositionToDraftDecodePosition(std::move(target_prefix_lengths), host_holder);
            }
            model_input.input_lengths = toCudaInt32(model_input.input_lengths, host_holder);
            return;
        }
    }

    // Legacy GPU fallback (older sp_output_buffer mirrors). With pre-allocated
    // propose_tokens_gpu (see MtpExecutor::prepareStreams), the primary fast
    // path above should always succeed. Keep this as a safety net for streams
    // missing the new device state APIs but having sp_output_buffer mirrors.
    std::vector<torch::Tensor> propose_slices_gpu;
    if (legacyGpuProposePathEnabled(batch_size)
        && collectLegacyProposeSlices(stream_groups.allStreams(), propose_slices_gpu)) {
        auto combo_tokens_gpu         = torch::cat(propose_slices_gpu, 0).to(torch::kInt32);
        model_input.combo_tokens      = std::move(combo_tokens_gpu);
        model_input.lm_output_indexes = makeCudaInt32Range(model_input.combo_tokens.numel());
        model_input.input_lengths     = toCudaInt32(model_input.input_lengths, host_holder);
        auto target_prefix_lengths    = toCudaInt32(model_input.sequence_lengths, host_holder);
        model_input.prefix_lengths    = target_prefix_lengths;
        model_input.sequence_lengths =
            normalDecodePositionToDraftDecodePosition(std::move(target_prefix_lengths), host_holder);
        return;
    }

    // Host fallback removed: pre-allocating propose_tokens_gpu in
    // MtpExecutor::prepareStreams (and makeFakeSPOutputBuffer) guarantees the
    // device fast paths above succeed. Reaching here means a stream lacks both
    // MTP device-state APIs and sp_output_buffer mirrors — a programming error.
    RTP_LLM_CHECK_WITH_INFO(false,
                            "prepareDecodeDraftModelInput: no device-side propose tokens available "
                            "(batch_size=%zu). All sp_output_buffer mirrors must be pre-allocated on CUDA.",
                            batch_size);
}

bool MtpBatchStreamProcessor::gatherMtpDecodeModelInputFromDeviceState(const StreamGroups& stream_groups,
                                                                       GptModelInputs&     model_input,
                                                                       TensorHolder&       host_holder) const {
    const size_t batch_size = stream_groups.size();
    if (batch_size == 0) {
        return false;
    }
    const auto all_streams = stream_groups.allStreams();
    for (const auto& stream : all_streams) {
        if (const char* reason = missingMtpStateReason(stream)) {
            logMtpStateFallback(stream, reason);
            return false;
        }
    }
    g_mtp_device_state_success_count.fetch_add(1, std::memory_order_relaxed);

    std::vector<torch::Tensor> target_last_slices_gpu;
    std::vector<torch::Tensor> propose_slices_gpu;
    std::vector<torch::Tensor> next_seq_len_slices_gpu;
    target_last_slices_gpu.reserve(batch_size);
    propose_slices_gpu.reserve(batch_size);
    next_seq_len_slices_gpu.reserve(batch_size);

    for (const auto& stream : all_streams) {
        const auto& accept_tokens  = stream->getAcceptTokensGpu();   // [1, propose+1]
        const auto& accept_len     = stream->getAcceptLenGpu();      // [1]
        const auto& propose_tokens = stream->getProposeTokensGpu();  // [1, token_stride]
        const auto& next_seq_len   = stream->getNextSeqLenGpu();     // [1]

        auto idx_t       = (accept_len - 1).to(torch::kLong);
        auto target_last = accept_tokens.squeeze(0).index_select(/*dim=*/0, idx_t);

        target_last_slices_gpu.push_back(target_last);
        propose_slices_gpu.push_back(lastColumnAsFlat(propose_tokens));
        next_seq_len_slices_gpu.push_back(next_seq_len);
    }

    auto target_last_gpu         = torch::cat(target_last_slices_gpu, 0).to(torch::kInt32);
    auto propose_gpu             = torch::cat(propose_slices_gpu, 0).to(torch::kInt32);
    auto pair_gpu                = interleaveTokenPairs(target_last_gpu, propose_gpu);
    auto next_seq_len_gpu_concat = torch::cat(next_seq_len_slices_gpu, 0);

    model_input.prefix_lengths = (next_seq_len_gpu_concat - 1).to(torch::kInt32);
    setVerifyPairInputs(model_input, std::move(pair_gpu), batch_size, propose_step_ + 1, host_holder);
    return true;
}

void MtpBatchStreamProcessor::prepareOneStepSpecDecodeModelInput(const StreamGroups& stream_groups,
                                                                 GptModelInputs&     model_input,
                                                                 TensorHolder&       host_holder) {
    const size_t batch_size = stream_groups.size();
    if (batch_size == 0) {
        return;
    }

    if (gatherMtpDecodeModelInputFromDeviceState(stream_groups, model_input, host_holder)) {
        return;
    }

    std::vector<torch::Tensor> target_last_slices;
    std::vector<torch::Tensor> propose_slices;
    target_last_slices.reserve(batch_size);
    propose_slices.reserve(batch_size);

    for (const auto& stream : stream_groups.allStreams()) {
        auto target_last = pickOneStepTargetLastToken(stream);
        auto propose     = pickOneStepDraftToken(stream);
        RTP_LLM_CHECK_WITH_INFO(
            target_last.defined(), "one-step MTP target token missing for stream %ld", stream->streamId());
        RTP_LLM_CHECK_WITH_INFO(
            propose.defined(), "one-step MTP draft token missing for stream %ld", stream->streamId());
        target_last_slices.push_back(toCudaInt32(target_last, host_holder));
        propose_slices.push_back(toCudaInt32(propose, host_holder));
    }

    auto target_last_gpu = torch::cat(target_last_slices, 0).to(torch::kInt32);
    auto propose_gpu     = torch::cat(propose_slices, 0).to(torch::kInt32);

    model_input.prefix_lengths = toCudaInt32(model_input.sequence_lengths, host_holder).clone();
    setVerifyPairInputs(
        model_input, interleaveTokenPairs(target_last_gpu, propose_gpu), batch_size, propose_step_ + 1, host_holder);
}

void MtpBatchStreamProcessor::updateDecodeDraftModelInput(GptModelInputs&        model_input,
                                                          const GptModelOutputs& model_output,
                                                          const torch::Tensor&   draft_token_ids,
                                                          TensorHolder&          host_holder) {
    int batch_size                 = model_input.combo_tokens.size(0);
    model_input.last_hidden_states = model_output.all_hidden_states;

    // here combo_tokens is a device buffer
    model_input.combo_tokens = draft_token_ids.reshape({batch_size});

    // Device-input is the only supported path: sequence_lengths must already be a
    // CUDA int32 tensor (published by gatherDecodeModelInput / prepareStreams).
    // Legacy CPU fallback removed — its .cpu()+clone+pin_memory triggered a sync.
    RTP_LLM_CHECK_WITH_INFO(
        model_input.sequence_lengths.defined() && model_input.sequence_lengths.is_cuda(),
        "updateDecodeDraftModelInput requires CUDA sequence_lengths "
        "(useMtpDeviceInput=%d, defined=%d, is_cuda=%d)",
        static_cast<int>(useMtpDeviceInput()),
        static_cast<int>(model_input.sequence_lengths.defined()),
        static_cast<int>(model_input.sequence_lengths.defined() && model_input.sequence_lengths.is_cuda()));
    model_input.sequence_lengths = (model_input.sequence_lengths + 1).to(torch::kInt32);
}

void MtpBatchStreamProcessor::updatePrefillPostDraftModelInput(GptModelInputs&        model_input,
                                                               const GptModelOutputs& model_output,
                                                               const SamplerOutput&   sampler_output,
                                                               TensorHolder&          host_holder,
                                                               const StreamGroups*    stream_groups) {
    model_input.last_hidden_states = model_output.all_hidden_states;
    const auto& new_all_token_ids  = sampler_output.token_ids;

    // set model_input.combo_tokens
    const int64_t batch_size   = new_all_token_ids.size(0);
    const int64_t token_stride = new_all_token_ids.size(1);

    // Device path: do the shift+append entirely on GPU via invokeMtpPrefillShiftAppend.
    // The legacy CPU path (3x .cpu() + pin_memory + for-loop) is gone — it forced
    // pageable D2H syncs every prefill+draft cycle.
    const auto    cuda_i32        = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    torch::Tensor input_lengths_d = toCudaInt32(model_input.input_lengths, host_holder);
    torch::Tensor combo_tokens_d  = toCudaInt32(model_input.combo_tokens, host_holder);
    torch::Tensor new_all_tokens_d =
        new_all_token_ids.is_cuda() ? new_all_token_ids : toCudaInt32(new_all_token_ids, host_holder);
    if (new_all_tokens_d.scalar_type() != torch::kInt32) {
        new_all_tokens_d = new_all_tokens_d.to(torch::kInt32);
    }
    if (!new_all_tokens_d.is_contiguous()) {
        new_all_tokens_d = new_all_tokens_d.contiguous();
    }

    if (stream_groups) {
        auto       streams = stream_groups->allStreams();
        const bool has_middle_chunk =
            std::any_of(streams.begin(), streams.end(), [](const auto& stream) { return stream->isMiddleChunk(); });
        if (has_middle_chunk) {
            auto    tails = torch::empty({batch_size}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
            auto    mask  = torch::zeros({batch_size}, torch::TensorOptions().dtype(torch::kBool).pinned_memory(true));
            int64_t row   = 0;
            for (const auto& stream : streams) {
                for (int i = 0; i < stream->nextBatchSize(); ++i, ++row) {
                    RTP_LLM_CHECK(row < batch_size);
                    const bool middle              = stream->isMiddleChunk();
                    mask.data_ptr<bool>()[row]     = middle;
                    tails.data_ptr<int32_t>()[row] = middle ? stream->nextChunkBoundaryToken() : 0;
                }
            }
            RTP_LLM_CHECK(row == batch_size);
            host_holder.hold_host(mask);
            host_holder.hold_host(tails);
            new_all_tokens_d = new_all_tokens_d.clone();
            new_all_tokens_d.select(1, token_stride - 1)
                .copy_(torch::where(mask.to(new_all_tokens_d.device(), true),
                                    tails.to(new_all_tokens_d.device(), true),
                                    new_all_tokens_d.select(1, token_stride - 1)));
        }
    }

    // batch_offsets[b] = cumulative input_lengths through batch b (inclusive end offset).
    auto batch_offsets_d  = input_lengths_d.cumsum(0).to(torch::kInt32);
    auto combo_tokens_out = torch::empty({combo_tokens_d.numel()}, cuda_i32);

#if USING_CUDA
    invokeMtpPrefillShiftAppend(combo_tokens_d,
                                input_lengths_d,
                                batch_offsets_d,
                                new_all_tokens_d,
                                combo_tokens_out,
                                static_cast<int32_t>(token_stride),
                                cuda_graph::graphGetCurrentStream().stream());
#else
    RTP_LLM_CHECK_WITH_INFO(false, "updatePrefillPostDraftModelInput requires CUDA");
#endif

    model_input.input_lengths = input_lengths_d;
    model_input.combo_tokens  = combo_tokens_out;
    (void)batch_size;  // batch_size verified inside kernel via input_lengths.numel()
}

void MtpBatchStreamProcessor::updateDecodePostDraftModelInput(
    GptModelInputs&                              model_input,
    const GptModelOutputs&                       model_output,
    const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
    const size_t                                 batch_size,
    torch::Tensor&                               hidden_states_d_t,
    TensorHolder&                                host_holder,
    torch::Tensor*                               selected_tokens) {
    // Keep dense accept_tokens for CUDA graph reuse; lm_output_indexes selects
    // only the last accepted position. All outputs stay on CUDA so the next
    // stream-async step can prepare without waiting for worker D2H.
    int total_tokens = (propose_step_ + 1) * batch_size;
    model_input.combo_tokens =
        toCudaInt32(speculative_sampler_output.accept_tokens.reshape({(int64_t)total_tokens}), host_holder);
    auto accept_len_d = toCudaInt32(speculative_sampler_output.accept_len, host_holder);
#if USING_CUDA
    if (mtpFusionEnabled()) {
        auto options = torch::TensorOptions().dtype(torch::kInt32).device(model_input.combo_tokens.device());
        model_input.lm_output_indexes = torch::empty({static_cast<int64_t>(batch_size)}, options);
        torch::Tensor no_selected_tokens;
        if (selected_tokens != nullptr) {
            *selected_tokens = torch::empty({static_cast<int64_t>(batch_size)}, options);
        }
        invokeMtpPostRejectionPrepare(accept_len_d,
                                      model_input.combo_tokens,
                                      model_input.lm_output_indexes,
                                      selected_tokens != nullptr ? *selected_tokens : no_selected_tokens,
                                      propose_step_ + 1,
                                      cuda_graph::graphGetCurrentStream().stream(),
                                      model_input.is_fake_stream);
    } else
#endif
    {
        model_input.lm_output_indexes =
            torch::arange(
                0, total_tokens, propose_step_ + 1, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA))
            + (accept_len_d - 1);
    }
    model_input.last_hidden_states = model_output.all_hidden_states;
    hidden_states_d_t              = model_input.last_hidden_states;
}

void MtpBatchStreamProcessor::updateOneStepDraftSamplerOutput(const StreamGroups& stream_groups,
                                                              SamplerOutput&      draft_sampler_output,
                                                              torch::Tensor&      draft_token_probs_d_t,
                                                              TensorHolder&       host_holder,
                                                              bool                compact_point_mass) {
    const size_t batch_size      = stream_groups.size();
    auto         draft_token_ids = emptyInt32OnPreferredDevice({(int64_t)batch_size, (int64_t)propose_step_});

    std::vector<torch::Tensor> draft_token_probs_list;
    std::vector<torch::Tensor> draft_token_id_slices;
    draft_token_id_slices.reserve(batch_size);

    for (const auto& stream : stream_groups.allStreams()) {
        auto sp_output_buffer = stream->getSPOutputBuffer();
        auto draft_token      = pickOneStepDraftToken(stream);
        RTP_LLM_CHECK_WITH_INFO(
            draft_token.defined(), "one-step MTP draft sampler token missing for stream %ld", stream->streamId());
        draft_token_id_slices.push_back(draft_token);

        // Prefer main-thread device-state all_probs; fallback is safe after
        // worker clear because clear runs after specUpdate writes all_probs.
        if (!compact_point_mass) {
            const auto& dev_probs = stream->getDraftAllProbsGpu();
            RTP_LLM_CHECK_WITH_INFO(dev_probs.defined() || (sp_output_buffer && sp_output_buffer->all_probs.defined()),
                                    "one-step MTP draft all_probs missing for stream %ld",
                                    stream->streamId());
            draft_token_probs_list.push_back(dev_probs.defined() ? dev_probs : sp_output_buffer->all_probs);
        }
    }

    if (!draft_token_id_slices.empty()) {
        draft_token_ids = torch::cat(draft_token_id_slices, 0)
                              .to(torch::kInt32)
                              .reshape({(int64_t)batch_size, (int64_t)propose_step_});
        if (useMtpDeviceInput() && !draft_token_ids.is_cuda()) {
            host_holder.hold_host(draft_token_ids);
            draft_token_ids = draft_token_ids.to(torch::kCUDA, /*non_blocking=*/true);
        }
    }

    draft_sampler_output.draft_point_mass = compact_point_mass;
    draft_token_probs_d_t = compact_point_mass ? torch::Tensor() : torch::stack(draft_token_probs_list, 0).contiguous();
    draft_sampler_output.all_probs = draft_token_probs_d_t;
    draft_sampler_output.token_ids = std::move(draft_token_ids);
}

void MtpBatchStreamProcessor::updateMultiStepDraftSamplerOutput(const StreamGroups&         stream_groups,
                                                                SamplerOutput&              draft_sampler_output,
                                                                torch::Tensor&              draft_token_ids_d_t,
                                                                torch::Tensor&              spec_token_ids_d_t,
                                                                torch::Tensor&              draft_token_probs_d_t,
                                                                std::vector<torch::Tensor>& draft_token_probs_list,
                                                                bool                        compact_point_mass) {
    draft_sampler_output.draft_point_mass = compact_point_mass;
    if (compact_point_mass) {
        RTP_LLM_CHECK(draft_token_probs_list.empty());
        draft_token_probs_d_t          = torch::Tensor();
        draft_sampler_output.all_probs = torch::Tensor();
        spec_token_ids_d_t             = draft_token_ids_d_t.slice(1, 1).contiguous();
        draft_sampler_output.token_ids = spec_token_ids_d_t;
        return;
    }
    std::vector<torch::Tensor> prev_draft_token_probs_list;
    for (const auto& stream : stream_groups.allStreams()) {
        auto sp_output_buffer = stream->getSPOutputBuffer();
        // Prefer device-state draft_all_probs (see comment in
        // updateOneStepDraftSamplerOutput for the same fallback contract).
        const auto& dev_probs = stream->getDraftAllProbsGpu();
        prev_draft_token_probs_list.push_back(dev_probs.defined() ? dev_probs : sp_output_buffer->all_probs);
    }

    auto pre_draft_token_probs = torch::stack(prev_draft_token_probs_list, 0).contiguous();
    draft_token_probs_list.insert(draft_token_probs_list.begin(), pre_draft_token_probs);

    draft_token_probs_d_t          = torch::cat(draft_token_probs_list, 1).contiguous();
    draft_sampler_output.all_probs = draft_token_probs_d_t;

    // draft_token_ids_d_t = draft_token_ids_d_t[:, 1:]
    spec_token_ids_d_t             = draft_token_ids_d_t.slice(1, 1).contiguous();
    draft_sampler_output.token_ids = spec_token_ids_d_t;
}

void MtpBatchStreamProcessor::preparePrefillSpecUpdateInfo(const StreamGroups&                stream_groups,
                                                           const MergedOutput&                prefill_output,
                                                           const MergedOutput&                propose_output,
                                                           const torch::Tensor&               draft_last_hidden_states,
                                                           const MtpTargetLogprobs&           target_logprobs,
                                                           const torch::Tensor&               new_tokens_all,
                                                           std::vector<StreamSpecUpdateInfo>& spec_update_infos) const {
    const auto& sampler_output       = prefill_output.sampler_output;
    const auto& draft_sampler_output = propose_output.sampler_output;
    const auto& draft_model_output   = propose_output.model_output;

    const auto& new_all_token_ids         = sampler_output.token_ids;
    const auto& propose_new_all_token_ids = draft_sampler_output.token_ids;

    RTP_LLM_LOG_DEBUG("new_all_token_ids = [%s]", tensorDebugStringWithData<int32_t>(new_all_token_ids).c_str());
    RTP_LLM_LOG_DEBUG("propose_new_all_token_ids = [%s]",
                      tensorDebugStringWithData<int64_t>(propose_new_all_token_ids).c_str());

    const size_t total_batch_size_out = stream_groups.totalSamplerBatchSizeOut();
    RTP_LLM_CHECK(total_batch_size_out == (size_t)new_all_token_ids.size(0));
    const size_t token_stride = new_all_token_ids.size(1);

    // The next verification starts with the emitted target token. Own its
    // storage because subsequent sampler calls can reuse token_ids buffers.
    const auto target_tokens_gpu = new_all_token_ids.select(1, token_stride - 1)
                                       .to(torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA),
                                           /*non_blocking=*/new_all_token_ids.is_cuda(),
                                           /*copy=*/true);

    // TODO(async): stream bookkeeping below still iterates token_ids/success
    // on CPU. Keep the .cpu() explicit until spec-update assembly is
    // device-native.
    const torch::Tensor new_all_token_ids_cpu =
        new_all_token_ids.is_cuda() ? new_all_token_ids.cpu() : new_all_token_ids;
    const torch::Tensor success_cpu = sampler_output.success.defined() ? sampler_output.success.cpu() : torch::Tensor();

    int batch_idx_in      = 0;
    int batch_idx_out     = 0;
    int token_offset      = 0;
    int target_row_offset = 0;

    for (auto& stream : stream_groups.allStreams()) {
        auto cur_batch_size  = stream->currentBatchSize();
        auto next_batch_size = stream->nextBatchSize();
        auto token_size      = stream->currentExecuteTokenSize();

        // normal stream info
        auto new_tokens = new_tokens_all.narrow(0, batch_idx_out, next_batch_size);
        for (size_t i = 0; i < next_batch_size; ++i) {
            new_tokens.data_ptr<int32_t>()[i] =
                new_all_token_ids_cpu.data_ptr<int32_t>()[(batch_idx_out + i) * token_stride + token_stride - 1];
        }

        for (int i = 0; i < cur_batch_size; ++i) {
            if (success_cpu.defined() && !(success_cpu.data_ptr<bool>()[batch_idx_in + i])) {
                stream->reportError(ErrorCode::UNKNOWN_ERROR, "sampler generate token id failed");
            }
        }

        // speculative decoding info
        torch::Tensor propose_all_probs;
        if (draft_sampler_output.all_probs.defined()) {
            propose_all_probs =
                draft_sampler_output.all_probs.narrow(0, batch_idx_out, next_batch_size).to(torch::kCUDA).clone();
        }

        torch::Tensor last_hidden_states;
        if (propose_step_ > 1 && !is_dspark_) {
            if (draft_last_hidden_states.defined() && draft_last_hidden_states.numel() > 0) {
                last_hidden_states = cloneHiddenSlice(draft_last_hidden_states, batch_idx_out, 1);
            } else {
                // CP prefill may use PyWrappedModel's last-hidden-only exit for
                // the draft model, yielding compact [batch, hidden] rows. The
                // non-CP/full-hidden path still yields [tokens, hidden].
                last_hidden_states = clonePrefillLastHiddenSlice(draft_model_output.all_hidden_states,
                                                                 batch_idx_out,
                                                                 token_offset,
                                                                 token_size,
                                                                 total_batch_size_out);
            }
        }

        const int64_t logprobs_offset =
            stream->generateConfig()->return_logprobs && !stream->hasLogprobsContentStarted() ? 1 : 0;
        const int64_t logprobs_count          = 1 - logprobs_offset;
        auto          content_tokens          = new_tokens.narrow(/*dim=*/1, logprobs_offset, logprobs_count);
        auto          compact_target_logprobs = gatherMtpTargetLogprobs(
            stream, target_logprobs, target_row_offset, next_batch_size, logprobs_count, content_tokens);

        spec_update_infos.push_back({new_tokens,
                                     1,
                                     -1,
                                     std::move(last_hidden_states),
                                     std::move(propose_all_probs),
                                     torch::Tensor(),
                                     target_tokens_gpu.narrow(0, batch_idx_out, next_batch_size),
                                     std::move(compact_target_logprobs.token_logprobs),
                                     std::move(compact_target_logprobs.top_logprob_token_ids),
                                     std::move(compact_target_logprobs.top_logprobs),
                                     true,
                                     false,
                                     static_cast<int32_t>(logprobs_offset)});

        batch_idx_in += cur_batch_size;
        batch_idx_out += next_batch_size;
        token_offset += token_size;
        if (stream->generateConfig()->return_logprobs) {
            target_row_offset += next_batch_size * logprobs_count;
        }
    }
    if (target_logprobs.defined()) {
        RTP_LLM_CHECK(target_row_offset == target_logprobs.token_logprobs.size(0));
    }
}

void MtpBatchStreamProcessor::finalizeDecodeTargetLogprobs(
    const StreamGroups&                          stream_groups,
    const speculative::SpeculativeSamplerOutput& spec_decode_output,
    MtpTargetLogprobs&                           target_logprobs) const {
    if (!target_logprobs.defined() || target_logprobs.finalized()) {
        return;
    }

    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    spec_decode_output.transfer_done_event->synchronize();
    auto selection = collectAcceptedMtpLogprobRows(stream_groups,
                                                   spec_decode_output.accept_len_cpu,
                                                   spec_decode_output.accept_tokens_cpu,
                                                   static_cast<int64_t>(propose_step_ + 1),
                                                   target_logprobs.dense_row_count);
    // Decode cannot know which speculative rows become content until
    // acceptance. Recompute K from only streams that actually contributed a
    // content suffix before launching the selected-row reduction.
    target_logprobs.requested_top_logprobs =
        std::min<int64_t>(selection.max_top_logprobs, target_logprobs.raw_logits.size(1));
    const auto& emitted_token_ids = target_logprobs.raw_logits.is_cuda() && spec_decode_output.accept_tokens.defined()
                                            && spec_decode_output.accept_tokens.is_cuda() ?
                                        spec_decode_output.accept_tokens :
                                        spec_decode_output.accept_tokens_cpu;
    finalizeSelectedMtpTargetLogprobs(target_logprobs, emitted_token_ids, selection.rows);
}

void MtpBatchStreamProcessor::prepareDecodeSpecUpdateInfo(
    const StreamGroups&                          stream_groups,
    const speculative::SpeculativeSamplerOutput& spec_decode_output,
    const MergedOutput&                          draft_prefill_output,
    MtpTargetLogprobs&                           target_logprobs,
    std::vector<StreamSpecUpdateInfo>&           spec_update_infos,
    const MtpDecodeDispatchSnapshot*             snapshot) const {
    if (snapshot) {
        const auto batch_size = static_cast<int64_t>(stream_groups.allStreams().size());
        RTP_LLM_CHECK(snapshot->ready != nullptr);
        RTP_LLM_CHECK((snapshot->compact_point_mass && !snapshot->all_probs.defined())
                      || (snapshot->all_probs.defined() && snapshot->all_probs.is_cuda()
                          && snapshot->all_probs.dim() == 2 && snapshot->all_probs.size(0) == batch_size));
        RTP_LLM_CHECK(snapshot->target_tokens.defined() && snapshot->target_tokens.is_cuda()
                      && snapshot->target_tokens.dim() == 1 && snapshot->target_tokens.size(0) == batch_size
                      && snapshot->target_tokens.scalar_type() == torch::kInt32);
        if (propose_step_ > 1 && !is_dspark_) {
            RTP_LLM_CHECK(snapshot->last_hidden_states.defined() && snapshot->last_hidden_states.is_cuda()
                          && snapshot->last_hidden_states.dim() == 2
                          && snapshot->last_hidden_states.size(0) == batch_size);
        }
        // draft_event precedes snapshot creation. Join the snapshot's own event
        // on this worker's CUDA stream; no host/device-wide synchronization.
        snapshot->ready->block(cuda_graph::graphGetCurrentStream());
    }
    if (target_logprobs.defined() && !target_logprobs.finalized()) {
        finalizeDecodeTargetLogprobs(stream_groups, spec_decode_output, target_logprobs);
    } else {
        // The regular bookkeeping path still consumes the CPU accept tensors.
        // An early-finalized payload has already waited this event; repeating
        // the completed event synchronization is cheap and keeps this method's
        // standalone contract unchanged.
        spec_decode_output.transfer_done_event->synchronize();
    }

    const auto& accept_len    = spec_decode_output.accept_len_cpu;
    const auto& accept_tokens = spec_decode_output.accept_tokens_cpu;

    const auto& draft_model_output   = draft_prefill_output.model_output;
    const auto& draft_sampler_output = draft_prefill_output.sampler_output;

    int batch_idx_in      = 0;
    int batch_idx_out     = 0;
    int token_offset      = 0;
    int target_row_offset = 0;

    for (auto& stream : stream_groups.allStreams()) {
        auto cur_batch_size  = stream->currentBatchSize();
        auto next_batch_size = stream->nextBatchSize();

        // speculative decoding info
        if (snapshot) {
            RTP_LLM_CHECK_WITH_INFO(next_batch_size == 1, "Async MTP snapshot requires one row per stream");
        }
        torch::Tensor propose_all_probs;
        if (snapshot) {
            if (snapshot->all_probs.defined()) {
                propose_all_probs = snapshot->all_probs.narrow(0, batch_idx_out, next_batch_size);
            }
        } else if (draft_sampler_output.all_probs.defined()) {
            propose_all_probs =
                draft_sampler_output.all_probs.narrow(0, batch_idx_out, next_batch_size).to(torch::kCUDA).clone();
        }

        // This scalar read runs on the bookkeeping worker after accept_len is
        // ready, so it does not sync the main thread. Move to main thread only
        // after replacing .item() with a device-side index.
        int cur_accept_len = accept_len[batch_idx_out].item<int>();

        torch::Tensor last_hidden_states;
        if (propose_step_ > 1 && !is_dspark_) {
            last_hidden_states =
                snapshot ? snapshot->last_hidden_states.narrow(0, batch_idx_out, 1) :
                           cloneHiddenSlice(draft_model_output.all_hidden_states, token_offset + cur_accept_len - 1, 1);
        }

        torch::Tensor accept_tokens_tensor =
            accept_tokens.narrow(0, batch_idx_out, next_batch_size).narrow(1, 0, cur_accept_len).contiguous();
        const int64_t logprobs_offset = stream->generateConfig()->return_logprobs ?
                                            stream->logprobsContentOffset(accept_tokens_tensor, cur_accept_len) :
                                            0;
        RTP_LLM_CHECK(logprobs_offset >= 0 && logprobs_offset <= cur_accept_len);
        const int64_t logprobs_count          = cur_accept_len - logprobs_offset;
        auto          content_tokens          = accept_tokens_tensor.narrow(/*dim=*/1, logprobs_offset, logprobs_count);
        auto          compact_target_logprobs = gatherMtpTargetLogprobs(
            stream, target_logprobs, target_row_offset, next_batch_size, logprobs_count, content_tokens);
        torch::Tensor target_token_gpu;
        if (snapshot) {
            target_token_gpu = snapshot->target_tokens.narrow(0, batch_idx_out, next_batch_size);
        } else if (spec_decode_output.accept_tokens.defined() && spec_decode_output.accept_tokens.is_cuda()) {
            target_token_gpu = spec_decode_output.accept_tokens.narrow(0, batch_idx_out, next_batch_size)
                                   .narrow(1, cur_accept_len - 1, 1)
                                   .reshape({static_cast<int64_t>(next_batch_size)})
                                   .to(torch::kInt32);
        }
        spec_update_infos.push_back({accept_tokens_tensor,
                                     cur_accept_len,
                                     -1,
                                     std::move(last_hidden_states),
                                     std::move(propose_all_probs),
                                     torch::Tensor(),
                                     std::move(target_token_gpu),
                                     std::move(compact_target_logprobs.token_logprobs),
                                     std::move(compact_target_logprobs.top_logprob_token_ids),
                                     std::move(compact_target_logprobs.top_logprobs),
                                     true,
                                     false,
                                     static_cast<int32_t>(logprobs_offset),
                                     1,
                                     cur_accept_len,
                                     propose_step_});
        if (is_dspark_) {
            const auto&   verified = spec_decode_output.verified_draft_lengths_cpu;
            const int64_t verified_count =
                verified.defined() ? verified[batch_idx_out].item<int32_t>() : spec_decode_output.verified_draft_length;
            RTP_LLM_CHECK_WITH_INFO(verified_count >= 0 && verified_count <= static_cast<int64_t>(propose_step_),
                                    "DSpark dispatch requires a valid verified draft count");
            spec_update_infos.back().speculative_verified_draft_tokens = verified_count;
        }

        token_offset += propose_step_ + 1;
        batch_idx_in += cur_batch_size;
        batch_idx_out += next_batch_size;
        if (stream->generateConfig()->return_logprobs) {
            target_row_offset += content_tokens.numel();
        }
    }
    if (target_logprobs.defined()) {
        RTP_LLM_CHECK(target_row_offset == target_logprobs.token_logprobs.size(0));
    }
}

void MtpBatchStreamProcessor::gatherHiddenStates(const StreamGroups& stream_groups, GptModelInputs& model_input) const {
    RTP_LLM_PROFILE_SCOPE("normal_engine.mtp_batch_stream_processor.gather_hidden_states");
    auto            all_streams = stream_groups.allStreams();
    c10::ScalarType dtype       = c10::ScalarType::Undefined;
    size_t          hidden_size = 0;

    // Prefer main-thread device-state hidden_states to avoid racing worker
    // writes to sp_output_buffer when DROP_BROAD_SYNC=1. Fallback covers older
    // or first-step streams without published device state.
    auto pick_hidden_states = [](const GenerateStreamPtr& stream) -> const torch::Tensor& {
        const auto& dev = stream->getLastHiddenStatesGpu();
        if (dev.defined()) {
            return dev;
        }
        return stream->getSPOutputBuffer()->hidden_states;
    };

    size_t all_hidden_tokens_num = 0;
    for (auto& stream : all_streams) {
        const auto& hidden_states = pick_hidden_states(stream);
        RTP_LLM_CHECK(hidden_states.defined());
        RTP_LLM_CHECK(hidden_states.dim() == 2);
        if (dtype == c10::ScalarType::Undefined) {
            dtype = hidden_states.scalar_type();
        } else {
            RTP_LLM_CHECK(dtype == hidden_states.scalar_type());
        }
        if (hidden_size == 0) {
            hidden_size = hidden_states.size(1);
        } else {
            RTP_LLM_CHECK(hidden_size == (size_t)hidden_states.size(1));
        }
        all_hidden_tokens_num += hidden_states.size(0);
    }

    // copy hidden
    torch::Tensor all_hidden_states;
    if (all_streams.size() == 0) {
        model_input.last_hidden_states = torch::Tensor();
        return;
    } else if (all_streams.size() == 1) {
        all_hidden_states = pick_hidden_states(all_streams.front());
    } else {
        RTP_LLM_PROFILE_SCOPE("normal_engine.mtp_batch_stream_processor.gather_hidden_states.fused_copy");
        all_hidden_states = torch::empty({(int64_t)all_hidden_tokens_num, (int64_t)hidden_size},
                                         torch::TensorOptions().dtype(dtype).device(torch::kCUDA));

        bool all_sources_fused_copy_ready = true;
        for (auto& stream : all_streams) {
            const auto& hidden_states = pick_hidden_states(stream);
            if (!hidden_states.is_cuda() || !hidden_states.is_contiguous()) {
                all_sources_fused_copy_ready = false;
                break;
            }
        }

        size_t accu_dst_offset = 0;
        if (all_sources_fused_copy_ready) {
            auto               dst_base = static_cast<char*>(all_hidden_states.data_ptr());
            FusedD2DCopyParams params;
            auto               flush_fused_copy = [&]() {
                if (params.num_copies > 0) {
                    fusedCopy(params);
                    params.clear();
                }
            };

            // Do not use execMultiMergeCopy here: its thrust::device_vector
            // metadata staging creates H2D work on this hot path. fusedCopy
            // passes copy metadata as kernel params and can be chunked.
            for (auto& stream : all_streams) {
                const auto& hidden_states    = pick_hidden_states(stream);
                size_t      hidden_copy_size = hidden_states.nbytes();
                if (params.num_copies == MAX_FUSED_D2D_COPIES) {
                    flush_fused_copy();
                }
                params.add(hidden_states.data_ptr(), dst_base + accu_dst_offset, hidden_copy_size);
                accu_dst_offset += hidden_copy_size;
            }
            flush_fused_copy();
        } else {
            size_t index = 0;
            for (auto& stream : all_streams) {
                const auto& hidden_states = pick_hidden_states(stream);
                auto        hidden_num    = hidden_states.size(0);
                all_hidden_states.narrow(0, index, hidden_num).copy_(hidden_states);
                index += hidden_num;
            }
        }
    }

    model_input.last_hidden_states = all_hidden_states;
}

namespace {
// DSpark anchor: the stream's newest committed token. Steady streams read the
// per-round GPU accept state; a fresh stream (first round after PD handoff)
// falls back to host token ids, where the handoff wrote the first generated
// token. The SPOutputBuffer is deliberately not consulted: prepareStreams
// zero-initializes it for dspark streams, so its content is noise here.
torch::Tensor dsparkNewestToken(const GenerateStreamPtr& stream, const GenerateStream::MtpAsyncDeviceState& state) {
    const auto& accept_tokens = state.accept_tokens_gpu;
    const auto& accept_len    = state.accept_len_gpu;
    if (accept_tokens.defined() && accept_tokens.is_cuda() && accept_len.defined() && accept_len.is_cuda()) {
        auto idx_t = (accept_len - 1).to(torch::kLong);
        return accept_tokens.squeeze(0).index_select(/*dim=*/0, idx_t);
    }
    if (stream->isFakeStream()) {
        return torch::zeros({1}, cudaInt32Options());
    }
    return stream->completeTokenIds()
        .index({0, static_cast<int64_t>(stream->seqLength()) - 1})
        .reshape({1})
        .to(torch::kInt32);
}

// Round-head per-stream state: the anchor (newest committed token) and the
// committed end (committed length - 1). The propose and verify builders read
// exactly the same stream state, so both consume this one derivation.
#if USING_CUDA
bool isRoundHeadCudaInt32(const torch::Tensor& tensor, int device) {
    return tensor.defined() && tensor.is_cuda() && tensor.scalar_type() == torch::kInt32
           && tensor.get_device() == device;
}

// The scheduler may reorder, compact or mix independently published states.
// Pass row pointers by value instead of assuming one contiguous previous batch.
bool acceptedTokenRow(const GenerateStream::MtpAsyncDeviceState& state, int device, MtpRoundHeadRow& row) {
    const auto& tokens = state.accept_tokens_gpu;
    const auto& length = state.accept_len_gpu;
    if (!isRoundHeadCudaInt32(tokens, device) || tokens.dim() != 2 || tokens.size(0) != 1 || tokens.size(1) <= 0
        || !isRoundHeadCudaInt32(length, device) || length.numel() != 1) {
        return false;
    }
    row.tokens       = tokens.data_ptr<int32_t>();
    row.accept_len   = length.data_ptr<int32_t>();
    row.token_stride = tokens.stride(1);
    row.token_count  = tokens.size(1);
    return true;
}

void holdRoundHeadSources(const std::vector<torch::Tensor>& sources, TensorHolder& holder) {
    const auto stream = cuda_graph::graphGetCurrentStream();
    for (const auto& tensor : sources) {
        // Publication replaces per-stream handles later in the round. Keep the
        // actual allocations, and register use if allocated on another stream.
        holder.hold(tensor);
        c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    }
}

bool fusedDSparkRoundHead(const StreamGroups&   stream_groups,
                          const GptModelInputs& model_input,
                          TensorHolder&         holder,
                          int32_t               width,
                          int32_t               mask_token,
                          torch::Tensor&        anchors,
                          torch::Tensor&        committed_ends,
                          torch::Tensor&        proposal_tokens) {
    const auto                   cuda_stream = at::cuda::getCurrentCUDAStream();
    const int                    device      = cuda_stream.device_index();
    const int64_t                batch_size  = stream_groups.size();
    std::vector<MtpRoundHeadRow> rows;
    std::vector<torch::Tensor>   sources;
    rows.reserve(batch_size);
    sources.reserve(3 * batch_size + 1);
    for (const auto& stream : stream_groups.allStreams()) {
        const auto      state = stream->getMtpAsyncDeviceState();
        MtpRoundHeadRow row;
        if (state.accept_tokens_gpu.defined() && state.accept_tokens_gpu.is_cuda() && state.accept_len_gpu.defined()
            && state.accept_len_gpu.is_cuda()) {
            if (!acceptedTokenRow(state, device, row)) {
                return false;
            }
            sources.push_back(state.accept_tokens_gpu);
            sources.push_back(state.accept_len_gpu);
        } else if (!stream->isFakeStream()) {
            const auto tokens = stream->completeTokenIds();
            const auto length = stream->seqLength();
            if (!tokens.device().is_cpu() || tokens.scalar_type() != torch::kInt32 || tokens.dim() != 2
                || tokens.size(0) < 1 || length <= 0 || length > tokens.size(1)) {
                return false;
            }
            row.anchor = tokens.data_ptr<int32_t>()[(length - 1) * tokens.stride(1)];
        }
        // Anchor and length availability are independent. In particular a new
        // PD request reads model_input's committed end without subtracting one.
        const auto& next = state.next_seq_len_gpu;
        if (next.defined() && next.is_cuda()) {
            if (!isRoundHeadCudaInt32(next, device) || next.numel() != 1) {
                return false;
            }
            row.sequence      = next.data_ptr<int32_t>();
            row.sequence_bias = -1;
            sources.push_back(next);
        } else {
            const auto& lengths = model_input.sequence_lengths;
            if (!lengths.defined() || lengths.scalar_type() != torch::kInt32 || lengths.dim() != 1
                || lengths.numel() < batch_size) {
                return false;
            }
            const auto* ptr = lengths.data_ptr<int32_t>() + rows.size() * lengths.stride(0);
            if (lengths.device().is_cpu()) {
                row.sequence_value = *ptr;
            } else if (isRoundHeadCudaInt32(lengths, device)) {
                row.sequence = ptr;
                sources.push_back(lengths);
            } else {
                return false;
            }
        }
        rows.push_back(row);
    }
    anchors         = emptyInt32OnCuda({batch_size});
    committed_ends  = emptyInt32OnCuda({batch_size});
    proposal_tokens = emptyInt32OnCuda({batch_size * width});
    holdRoundHeadSources(sources, holder);
    invokeMtpDSparkRoundHeadPrepare(
        rows, anchors, committed_ends, proposal_tokens, width, mask_token, cuda_stream.stream());
    return true;
}
#endif

std::pair<torch::Tensor, torch::Tensor>
dsparkRoundHeadState(const StreamGroups& stream_groups, const GptModelInputs& model_input, TensorHolder& host_holder) {
    const int64_t              batch_size = static_cast<int64_t>(stream_groups.size());
    std::vector<torch::Tensor> anchors;
    std::vector<torch::Tensor> committed_end_parts;
    anchors.reserve(batch_size);
    committed_end_parts.reserve(batch_size);
    // Both arms are per-stream, mirroring the anchors: a fresh stream
    // (proposal-less PD handoff, no device state yet) has no bookkeeping
    // worker in flight, so its host sequence length is safe; steady streams
    // must use the device value, which under stream-async can be ahead of
    // the host copy. A batch-wide host fallback would shift the steady
    // streams' geometry backwards whenever one fresh stream joins the batch.
    torch::Tensor host_seq_lens;
    int64_t       idx = 0;
    for (const auto& stream : stream_groups.allStreams()) {
        const auto state = stream->getMtpAsyncDeviceState();
        anchors.push_back(toCudaInt32(dsparkNewestToken(stream, state), host_holder).reshape({1}));
        const auto& next_seq_len = state.next_seq_len_gpu;
        if (next_seq_len.defined() && next_seq_len.is_cuda()) {
            committed_end_parts.push_back((next_seq_len.reshape({1}) - 1).to(torch::kInt32));
        } else {
            if (!host_seq_lens.defined()) {
                host_seq_lens = toCudaInt32(model_input.sequence_lengths, host_holder);
            }
            committed_end_parts.push_back(host_seq_lens.narrow(0, idx, 1));
        }
        ++idx;
    }
    auto anchors_cat    = torch::cat(anchors, 0);
    auto committed_ends = torch::cat(committed_end_parts, 0);
    return {std::move(anchors_cat), std::move(committed_ends)};
}

}  // namespace

DSparkRoundState MtpBatchStreamProcessor::buildDSparkRoundState(const StreamGroups&   groups,
                                                                const GptModelInputs& input,
                                                                TensorHolder&         holder) const {
    if (groups.empty())
        return {};
    RTP_LLM_CHECK_WITH_INFO(dspark_mask_token_id_ >= 0 && propose_step_ > 0, "invalid DSpark draft geometry");
    DSparkRoundState result;
#if USING_CUDA
    if (!fusedDSparkRoundHead(groups,
                              input,
                              holder,
                              propose_step_ + static_cast<int>(!dspark_sample_from_anchor_),
                              dspark_mask_token_id_,
                              result.anchors,
                              result.committed_ends,
                              result.proposal_tokens))
#endif
    {
        auto state            = dsparkRoundHeadState(groups, input, holder);
        result.anchors        = std::move(state.first);
        result.committed_ends = std::move(state.second);
    }
    // GLM uses its per-request committed end as the ordinary rotary position.
    RTP_LLM_CHECK_WITH_INFO(model_input_gatherer_config_.mm_position_ids_style == PositionIdsStyle::DEFAULT,
                            "GLM DSpark requires the default position layout");
    if (model_input_gatherer_config_.has_positional_encoding) {
        result.position_bases = result.committed_ends.reshape({-1, 1});
    }
    return result;
}

void MtpBatchStreamProcessor::prepareDSparkProposeModelInput(const DSparkRoundState& state,
                                                             GptModelInputs&         input,
                                                             TensorHolder&           holder) {
    mtp::prepareDSparkProposeInput(input,
                                   state,
                                   propose_step_,
                                   dspark_mask_token_id_,
                                   dspark_sample_from_anchor_,
                                   dspark_propose_input_buffers_,
                                   holder);
}

void MtpBatchStreamProcessor::updateDecodePostDSparkCommitInput(GptModelInputs&      model_input,
                                                                const torch::Tensor& target_features,
                                                                size_t               batch_size) {
    RTP_LLM_CHECK_WITH_INFO(target_features.defined(),
                            "dspark decode tail: target MTP hidden buffer did not provide aux features");
    RTP_LLM_CHECK_WITH_INFO(model_input.combo_tokens.defined() && model_input.input_lengths.defined()
                                && model_input.input_lengths.numel() == static_cast<int64_t>(batch_size),
                            "dspark decode tail: verify tokens/lengths must describe the current batch");
    RTP_LLM_CHECK_WITH_INFO(target_features.dim() == 2 && target_features.size(0) == model_input.combo_tokens.numel(),
                            "dspark decode tail: aux rows %ld != verify token rows %ld",
                            target_features.size(0),
                            model_input.combo_tokens.numel());

    // Commit reuses dense or packed target verify geometry verbatim, independent
    // of rejection. Later rounds overwrite rows beyond the accepted prefix.
    // Only the rank-local target feature tensor is rebound here.
    model_input.is_target_verify   = true;
    model_input.last_hidden_states = target_features;
}

}  // namespace rtp_llm
