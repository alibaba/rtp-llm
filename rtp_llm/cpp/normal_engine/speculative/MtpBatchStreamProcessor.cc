#include "rtp_llm/cpp/normal_engine/speculative/MtpCompute.h"
#include "rtp_llm/cpp/models/Sampler.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpTargetLogprobs.h"
#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalInputUtils.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
// Shared sampling-temperature policy: the same predicate the CUDA sampler uses
// to decide that this round's temperature is folded into the force_topk
// candidates, so the logits-ownership decision below cannot drift from it.
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorStates.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalInputUtils.h"
#include "rtp_llm/cpp/utils/TensorDebugUtils.h"
#include "rtp_llm/cpp/utils/StringUtil.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#include <c10/cuda/CUDACachingAllocator.h>
#include <ATen/cuda/CachingHostAllocator.h>
#endif
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <numeric>
#include <string>
#include <vector>
#include <cstring>

namespace rtp_llm {
using namespace mtp_input;
namespace {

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

}  // namespace

torch::Tensor MtpBatchStreamProcessor::advanceEngramTokenWindows(const torch::Tensor& anchor,
                                                                 const torch::Tensor& tokens,
                                                                 const torch::Tensor& lengths) {
#if USING_CUDA
    auto fused = tryMtpAdvanceEngramTokenWindows(anchor, tokens, lengths);
    if (fused.defined()) {
        return fused;
    }
#endif
    auto chronological = torch::cat({anchor.flip({1}), tokens}, 1);
    auto indexes       = lengths.reshape({-1, 1}).to(torch::kLong)
                   + torch::arange(3, -1, -1, lengths.options().dtype(torch::kLong)).reshape({1, 4});
    return chronological.gather(1, indexes);
}

torch::Tensor MtpBatchStreamProcessor::advanceLinearCacheBlockTable(const torch::Tensor& current_table,
                                                                    const torch::Tensor& previous_seq_lengths,
                                                                    const torch::Tensor& accept_lengths,
                                                                    const std::vector<bool>& state_block_groups,
                                                                    int64_t seq_size_per_block) {
    return advanceLinearCacheBlockTable(current_table,
                                        previous_seq_lengths,
                                        accept_lengths,
                                        state_block_groups,
                                        std::vector<int64_t>(state_block_groups.size(), seq_size_per_block));
}

torch::Tensor MtpBatchStreamProcessor::advanceLinearCacheBlockTable(const torch::Tensor& current_table,
                                                                    const torch::Tensor& previous_seq_lengths,
                                                                    const torch::Tensor& accept_lengths,
                                                                    const std::vector<bool>&          state_block_groups,
                                                                    const std::vector<int64_t>&        group_spans) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.advance_linear_cache_block_table");
    RTP_LLM_CHECK_WITH_INFO(current_table.defined() && current_table.is_cuda()
                                && current_table.scalar_type() == torch::kInt32 && current_table.dim() == 3,
                            "MTP cache snapshot source must be CUDA int32 [group,batch,blocks]");
    RTP_LLM_CHECK_WITH_INFO(previous_seq_lengths.defined() && previous_seq_lengths.is_cuda()
                                && previous_seq_lengths.scalar_type() == torch::kInt32
                                && previous_seq_lengths.dim() == 1,
                            "MTP cache snapshot previous_seq_lengths must be CUDA int32 [batch]");
    RTP_LLM_CHECK_WITH_INFO(accept_lengths.defined() && accept_lengths.is_cuda()
                                && accept_lengths.scalar_type() == torch::kInt32 && accept_lengths.dim() == 1,
                            "MTP cache snapshot accept_lengths must be CUDA int32 [batch]");
    const int64_t group_count = current_table.size(0);
    const int64_t batch_size  = current_table.size(1);
    const int64_t block_count = current_table.size(2);
    RTP_LLM_CHECK_WITH_INFO(static_cast<int64_t>(state_block_groups.size()) == group_count,
                            "MTP cache snapshot group count mismatch: table=%ld config=%zu",
                            group_count,
                            state_block_groups.size());
    RTP_LLM_CHECK_WITH_INFO(static_cast<int64_t>(group_spans.size()) == group_count,
                            "MTP cache snapshot span count mismatch: table=%ld spans=%zu",
                            group_count,
                            group_spans.size());
    for (int64_t group_id = 0; group_id < group_count; ++group_id) {
        if (state_block_groups[static_cast<size_t>(group_id)]) {
            RTP_LLM_CHECK_WITH_INFO(group_spans[static_cast<size_t>(group_id)] > 0,
                                    "MTP state cache snapshot span must be positive: group=%ld span=%ld",
                                    group_id,
                                    group_spans[static_cast<size_t>(group_id)]);
        }
    }
    RTP_LLM_CHECK_WITH_INFO(previous_seq_lengths.numel() == batch_size && accept_lengths.numel() == batch_size,
                            "MTP cache snapshot batch mismatch: table=%ld previous=%ld accept=%ld",
                            batch_size,
                            previous_seq_lengths.numel(),
                            accept_lengths.numel());
    // Clone so later input-buffer reuse cannot overwrite the snapshot.
    if (batch_size == 0 || block_count == 0
        || std::find(state_block_groups.begin(), state_block_groups.end(), true) == state_block_groups.end()) {
        return current_table.clone();
    }

#if USING_CUDA
    if (group_count > 0 && group_count <= 64 && current_table.is_contiguous()
        && previous_seq_lengths.is_contiguous() && accept_lengths.is_contiguous()) {
        uint64_t linear_group_mask  = 0;
        int64_t  common_linear_span = -1;
        bool     uniform_linear_span = true;
        for (int64_t g = 0; g < group_count; ++g) {
            if (state_block_groups[static_cast<size_t>(g)]) {
                linear_group_mask |= (1ULL << g);
                const int64_t span = group_spans[static_cast<size_t>(g)];
                if (common_linear_span < 0) {
                    common_linear_span = span;
                } else if (common_linear_span != span) {
                    uniform_linear_span = false;
                }
            }
        }
        if (linear_group_mask == 0) {
            return current_table.clone();
        }
        if (uniform_linear_span && common_linear_span > 0) {
            auto next_table = torch::empty_like(current_table);
            invokeAdvanceLinearCacheBlockTable(current_table,
                                               next_table,
                                               previous_seq_lengths,
                                               accept_lengths,
                                               common_linear_span,
                                               linear_group_mask,
                                               cuda_graph::graphGetCurrentStream().stream());
            return next_table;
        }
    }
#endif

    // Vectorize LinearBlocksUtil.h's two sequential swaps over requests, in
    // each group's own block-table coordinates. The caller checks effective
    // per-request row capacities; block_count also includes padding from
    // other requests/groups and cannot establish that contract itself.
    const auto long_options = current_table.options().dtype(torch::kInt64);
    const auto identity =
        torch::arange(block_count, long_options).reshape({1, block_count}).expand({batch_size, block_count});
    auto accept         = accept_lengths.to(torch::kInt64);
    auto current_cached = previous_seq_lengths.to(torch::kInt64) - 1;
    auto next_cached    = current_cached + accept;
    auto active         = accept > 1;
    auto zeros          = torch::zeros_like(current_cached);

    const auto build_permutation = [&](int64_t seq_size_per_block) {
        auto permutation = identity.clone();
        auto apply_swap = [&](torch::Tensor source, torch::Tensor destination, const torch::Tensor& enabled) {
            auto safe_source        = torch::where(enabled, source, zeros);
            auto safe_destination   = torch::where(enabled, destination, zeros);
            auto source_values      = permutation.gather(1, safe_source.unsqueeze(1)).squeeze(1);
            auto destination_values = permutation.gather(1, safe_destination.unsqueeze(1)).squeeze(1);
            permutation.scatter_(
                1, safe_source.unsqueeze(1), torch::where(enabled, destination_values, source_values).unsqueeze(1));
            permutation.scatter_(1,
                                 safe_destination.unsqueeze(1),
                                 torch::where(enabled, source_values, destination_values).unsqueeze(1));
        };

        auto cached_swap_needed = torch::remainder(current_cached + 1, seq_size_per_block)
                                  > torch::remainder(next_cached + seq_size_per_block - 1, seq_size_per_block);
        auto cached_source = torch::floor_divide(current_cached, seq_size_per_block)
                             + (seq_size_per_block - torch::remainder(current_cached, seq_size_per_block) - 1);
        auto cached_destination = torch::floor_divide(next_cached, seq_size_per_block) - 1;
        apply_swap(cached_source, cached_destination, active & cached_swap_needed);

        auto final_source      = torch::floor_divide(current_cached, seq_size_per_block) + accept - 1;
        auto final_destination = torch::floor_divide(next_cached - 1, seq_size_per_block);
        apply_swap(final_source, final_destination, active);
        return permutation;
    };

    auto          next_table = current_table.clone();
    int64_t       last_span  = 0;
    torch::Tensor permutation;
    for (int64_t group_id = 0; group_id < group_count; ++group_id) {
        if (!state_block_groups[static_cast<size_t>(group_id)]) {
            continue;
        }
        const auto span = group_spans[static_cast<size_t>(group_id)];
        if (span != last_span) {
            permutation = build_permutation(span);
            last_span   = span;
        }
        next_table.select(0, group_id).copy_(current_table.select(0, group_id).gather(1, permutation));
    }
    return next_table;
}

void MtpBatchStreamProcessor::expandTargetVerifyPositionIds(const StreamGroups&  stream_groups,
                                                            GptModelInputs&      model_input,
                                                            const torch::Tensor& authoritative_prefix_lengths,
                                                            size_t               query_len) const {
    if (!model_input.combo_position_ids.defined()) {
        return;
    }

    // Host-only callers must already own their metadata. Pending rows use
    // an authoritative device prefix instead of introducing a fallback wait.
    if (!authoritative_prefix_lengths.defined()) {
        for (const auto& stream : stream_groups.allStreams()) {
            RTP_LLM_CHECK_WITH_INFO(!stream->hasPendingAsyncBookkeeping(),
                                    "pending MTP positions require an authoritative device prefix");
        }
    }

    const size_t target_width           = query_len ? query_len : propose_step_ + 1;
    const size_t position_id_len_factor = model_input_gatherer_config_.position_id_len_factor;
    RTP_LLM_CHECK_WITH_INFO(position_id_len_factor > 0
                                && model_input.combo_position_ids.numel() % position_id_len_factor == 0,
                            "MTP target verify position ids must contain complete position rows: numel=%ld factor=%zu",
                            model_input.combo_position_ids.numel(),
                            position_id_len_factor);
    const size_t batch_size = model_input.combo_position_ids.numel() / position_id_len_factor;
    // Device-state target verify broadcasts CUDA positions from rank 0. Keep
    // the receiver on that same device: a CPU placeholder would make the Python
    // NCCL bridge upload it and synchronously copy the result back to the host.
    if (authoritative_prefix_lengths.defined()) {
        RTP_LLM_CHECK_WITH_INFO(authoritative_prefix_lengths.is_cuda()
                                    && authoritative_prefix_lengths.scalar_type() == torch::kInt32
                                    && authoritative_prefix_lengths.dim() == 1
                                    && authoritative_prefix_lengths.numel() == static_cast<int64_t>(batch_size)
                                    && authoritative_prefix_lengths.is_contiguous(),
                                "MTP authoritative prefix lengths must be contiguous CUDA int32 [B]: "
                                "cuda=%d dtype=%d dim=%ld numel=%ld batch=%zu contiguous=%d",
                                authoritative_prefix_lengths.is_cuda(),
                                static_cast<int>(authoritative_prefix_lengths.scalar_type()),
                                authoritative_prefix_lengths.dim(),
                                authoritative_prefix_lengths.numel(),
                                batch_size,
                                authoritative_prefix_lengths.is_contiguous());
    }

    if (stream_groups.empty() && authoritative_prefix_lengths.defined()) {
        model_input.combo_position_ids =
            torch::zeros({static_cast<int64_t>(batch_size * target_width * position_id_len_factor)},
                         torch::TensorOptions(torch::kInt32).device(authoritative_prefix_lengths.device()));
        return;
    }
    if (stream_groups.empty()) {
        // Non-driver TP ranks only need a correctly shaped placeholder here; draftModelDecode broadcasts rank0's
        // stream-derived combo_position_ids into this storage before target verify.
        model_input.combo_position_ids = torch::zeros(
            {static_cast<int64_t>(batch_size * target_width * position_id_len_factor)},
            torch::TensorOptions(torch::kInt32).pinned_memory(true));
        return;
    }

    RTP_LLM_CHECK_WITH_INFO(stream_groups.size() == batch_size,
                            "MTP target verify position batch mismatch: streams=%zu position_rows=%zu",
                            stream_groups.size(),
                            batch_size);

    if (authoritative_prefix_lengths.defined()) {
#if USING_CUDA
        std::vector<int32_t> base_buf(batch_size * position_id_len_factor);
        std::vector<int32_t> anchor_buf(batch_size);
        bool                 all_zero_offset = true;
        size_t               batch_idx       = 0;
        for (const auto& stream : stream_groups.allStreams()) {
            int32_t*      base_ptr = base_buf.data() + batch_idx * position_id_len_factor;
            const int32_t anchor   = stream->generateNextPositionId(base_ptr, stream->inputLength());
            anchor_buf[batch_idx]  = anchor;
            for (size_t dim = 0; dim < position_id_len_factor; ++dim) {
                if (base_ptr[dim] != anchor) {
                    all_zero_offset = false;
                }
            }
            ++batch_idx;
        }
        if (all_zero_offset) {
            const auto cuda_i32 =
                torch::TensorOptions().dtype(torch::kInt32).device(authoritative_prefix_lengths.device());
            auto out = torch::empty({static_cast<int64_t>(batch_size * target_width * position_id_len_factor)}, cuda_i32);
            invokeExpandTargetVerifyPositionIds(authoritative_prefix_lengths,
                                                out,
                                                static_cast<int64_t>(batch_size),
                                                static_cast<int64_t>(target_width),
                                                static_cast<int64_t>(position_id_len_factor),
                                                cuda_graph::graphGetCurrentStream().stream());
            model_input.combo_position_ids = std::move(out);
            return;
        }
        // Fallback for non-zero per-axis MRoPE offset (e.g. multimodal).
        auto target_combo_position_ids = torch::empty(
            {static_cast<int64_t>(batch_size * position_id_len_factor)},
            torch::TensorOptions(torch::kInt32).pinned_memory(true));
        std::memcpy(target_combo_position_ids.data_ptr<int32_t>(), base_buf.data(), base_buf.size() * sizeof(int32_t));
        auto host_position_anchors = torch::empty(
            {static_cast<int64_t>(batch_size)}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
        std::memcpy(
            host_position_anchors.data_ptr<int32_t>(), anchor_buf.data(), anchor_buf.size() * sizeof(int32_t));
        const auto cuda_i32 =
            torch::TensorOptions().dtype(torch::kInt32).device(authoritative_prefix_lengths.device());
        auto base_gpu = target_combo_position_ids.to(cuda_i32, /*non_blocking=*/true)
                            .reshape({static_cast<int64_t>(batch_size), static_cast<int64_t>(position_id_len_factor)});
        auto host_anchor_gpu = host_position_anchors.to(cuda_i32, /*non_blocking=*/true);
        auto delta           = authoritative_prefix_lengths - host_anchor_gpu;
        auto steps = torch::arange(target_width, cuda_i32).reshape({1, static_cast<int64_t>(target_width), 1});
        model_input.combo_position_ids =
            (base_gpu.unsqueeze(1) + delta.reshape({static_cast<int64_t>(batch_size), 1, 1}) + steps).reshape({-1});
        return;
#endif
    }

    // Host-only or non-CUDA path.
    const size_t host_steps = authoritative_prefix_lengths.defined() ? 1 : target_width;
    auto         target_combo_position_ids = torch::empty(
        {static_cast<int64_t>(batch_size * host_steps * position_id_len_factor)},
        torch::TensorOptions(torch::kInt32).pinned_memory(true));
    int*   dst_position_ids = target_combo_position_ids.data_ptr<int>();
    size_t batch_idx        = 0;
    auto   host_position_anchors =
        authoritative_prefix_lengths.defined() ?
              torch::empty({static_cast<int64_t>(batch_size)}, torch::TensorOptions(torch::kInt32).pinned_memory(true)) :
              torch::Tensor();
    for (const auto& stream : stream_groups.allStreams()) {
        int*          base_position_ids    = dst_position_ids + batch_idx * host_steps * position_id_len_factor;
        const int32_t host_position_anchor = authoritative_prefix_lengths.defined() ?
                                                 stream->generateNextPositionId(base_position_ids, stream->inputLength()) :
                                                 stream->generateNextPositionId(base_position_ids);
        if (host_position_anchors.defined()) {
            host_position_anchors.data_ptr<int32_t>()[batch_idx] = host_position_anchor;
        }
        for (size_t step = 1; step < host_steps; ++step) {
            int* step_position_ids = base_position_ids + step * position_id_len_factor;
            for (size_t dim = 0; dim < position_id_len_factor; ++dim) {
                step_position_ids[dim] = base_position_ids[dim] + step;
            }
        }
        batch_idx++;
    }

    if (!authoritative_prefix_lengths.defined()) {
        model_input.combo_position_ids = std::move(target_combo_position_ids);
        return;
    }

    // Keep device-state prefix_lengths authoritative without a GPU-to-CPU
    // synchronization. Shift the host-derived base by the device-vs-host text
    // position delta, preserving any MRoPE per-axis offset, then add verify
    // steps entirely on the current CUDA stream.
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(authoritative_prefix_lengths.device());
    // The Torch pinned allocator records the asynchronous copy's lifetime.
    auto base_gpu = target_combo_position_ids.to(cuda_i32, /*non_blocking=*/true)
                        .reshape({static_cast<int64_t>(batch_size), static_cast<int64_t>(position_id_len_factor)});
    auto host_anchor_gpu = host_position_anchors.to(cuda_i32, /*non_blocking=*/true);
    auto delta           = authoritative_prefix_lengths - host_anchor_gpu;
    auto steps           = torch::arange(target_width, cuda_i32).reshape({1, static_cast<int64_t>(target_width), 1});
    model_input.combo_position_ids =
        (base_gpu.unsqueeze(1) + delta.reshape({static_cast<int64_t>(batch_size), 1, 1}) + steps).reshape({-1});
}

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

namespace {

// Fallback-hit counters. Each counter is incremented when a hot-path
// gather/prepare function falls through to the legacy CPU/GPU mixed path.
// The counters are read by the rate-limited log emitter below; production
// monitoring should prefer the kmonitor metric `executor.mtp.async_fallback.reason` once it is wired, but this
// in-process counter provides immediate visibility today without requiring a metrics-schema change.
std::atomic<uint64_t> g_mtp_device_state_fallback_count{0};
std::atomic<uint64_t> g_mtp_device_state_success_count{0};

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
    static const bool enabled = []() {
        const char* env = std::getenv("RTP_LLM_DEVICE_INPUT");
        bool        on  = (env != nullptr && std::string(env) == "1");
        RTP_LLM_LOG_INFO("[mtp-device-input] RTP_LLM_DEVICE_INPUT=%s -> processor enabled=%d",
                         env ? env : "(unset)",
                         static_cast<int>(on));
        return on;
    }();
    return enabled;
}

bool useMtpDeviceState() {
    const char* stream_async = std::getenv("RTP_LLM_STREAM_ASYNC");
    const char* device_state = std::getenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
    return (stream_async != nullptr && std::string(stream_async) == "1")
           || (device_state != nullptr && std::string(device_state) == "1");
}

torch::Tensor emptyInt32OnPreferredDevice(std::initializer_list<int64_t> shape) {
    auto options = torch::TensorOptions().dtype(torch::kInt32).device(useMtpDeviceInput() ? torch::kCUDA : torch::kCPU);
    if (!useMtpDeviceInput()) {
        options = options.pinned_memory(true);
    }
    return torch::empty(shape, options);
}

torch::Tensor uploadHandoffInput(const torch::Tensor& tensor) {
#if USING_CUDA || USING_ROCM
    if (tensor.defined() && tensor.device().is_cpu()) {
        RTP_LLM_PROFILE_SCOPE("mtp.upload_handoff_input");
        // First-round MTP inputs are copied and consumed on the execution stream.
        return tensor.to(torch::kCUDA, /*non_blocking=*/tensor.is_pinned());
    }
#endif
    return tensor;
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

torch::Tensor pickOneStepTargetLastToken(const GenerateStreamPtr& stream) {
    const auto  state         = stream->getMtpAsyncDeviceState();
    const auto& accept_tokens = state.accept_tokens_gpu;
    const auto& accept_len    = state.accept_len_gpu;
    if (useMtpDeviceState() && accept_tokens.defined() && accept_tokens.is_cuda() && accept_len.defined()
        && accept_len.is_cuda()) {
        auto idx_t = (accept_len - 1).to(torch::kLong);
        return accept_tokens.squeeze(0).index_select(/*dim=*/0, idx_t);
    }

    auto sp_output_buffer = stream->getSPOutputBuffer();
    if (!sp_output_buffer) {
        return torch::Tensor();
    }
    return columnAsFlat(sp_output_buffer->tokens, 0);
}

torch::Tensor pickOneStepDraftToken(const GenerateStreamPtr& stream) {
    const auto& state_propose = stream->getProposeTokensGpu();
    if (useMtpDeviceState() && state_propose.defined()) {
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
    // The carried target token is counted in committed_len, but shifted
    // draft KV has only committed_len - 1 entries before the next proposal.
    return (toCudaInt32(committed_len, host_holder) - 1).to(torch::kInt32);
}

torch::Tensor normalDecodePositionToDraftDecodePosition(const torch::Tensor& normal_decode_position,
                                                        TensorHolder&        host_holder) {
    auto position = toCudaInt32(normal_decode_position, host_holder);
    if (!position.defined() || position.numel() == 0) {
        return position;
    }
    return position;
}

torch::Tensor interleaveTokenPairs(const torch::Tensor& first, const torch::Tensor& second) {
    return torch::stack({first, second}, /*dim=*/1).reshape({-1});
}

// Snapshot one prefix per request before expanding all verify rows on device.
void copyScoreSamplerTokenIds(torch::Tensor&       history,
                              const torch::Tensor& complete_token_ids,
                              int64_t              stream_idx,
                              int64_t              seq_len) {
    if (seq_len <= 0) {
        return;
    }
    auto dst = history.narrow(0, stream_idx, 1).narrow(1, 0, seq_len);
    auto src = complete_token_ids.narrow(0, 0, 1).narrow(1, 0, seq_len);
    dst.copy_(src);
}

torch::Tensor expandSpecSamplerTokenIds(const torch::Tensor& history_host,
                                        const torch::Tensor& draft_token_ids,
                                        const torch::Tensor& sequence_lengths,
                                        const torch::Device& device) {
    const auto batch        = history_host.size(0);
    const auto width        = history_host.size(1);
    const auto gamma        = draft_token_ids.size(1);
    const auto rows         = gamma + 1;
    auto       history      = history_host.to(device, /*non_blocking=*/true);
    auto       draft        = draft_token_ids.to(device, /*non_blocking=*/true).contiguous();
    auto       base_lengths = sequence_lengths.view({batch, rows})
                            .select(1, 0)
                            .to(torch::kLong)
                            .contiguous()
                            .to(device, /*non_blocking=*/true);
    auto matrix = torch::empty({batch, rows, width}, history.options());
    invokeMtpSpecSamplerTokenMatrix(history, draft, base_lengths, matrix, gamma);
    return matrix.view({batch * rows, width});
}

const char* missingMtpStateReason(const GenerateStream::MtpAsyncDeviceState& state) {
    if (!state.accept_tokens_gpu.defined()) {
        return "accept_tokens_gpu_missing";
    }
    if (!state.accept_len_gpu.defined()) {
        return "accept_len_gpu_missing";
    }
    if (!state.propose_tokens_gpu.defined()) {
        return "propose_tokens_gpu_missing";
    }
    if (!state.next_seq_len_gpu.defined()) {
        return "next_seq_len_gpu_missing";
    }
    return nullptr;
}

void logMtpStateFallback(const GenerateStreamPtr& stream, const char* reason) {
    const uint64_t count = g_mtp_device_state_fallback_count.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!shouldLogFallback(count)) {
        return;
    }
    const auto mtp_state        = stream->getMtpAsyncDeviceState();
    auto       sp_output_buffer = stream->getSPOutputBuffer();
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
        const auto    state = stream->getMtpAsyncDeviceState();
        torch::Tensor gpu_t = state.propose_tokens_gpu;
        if (!gpu_t.defined() || !gpu_t.is_cuda()) {
            if (!stream->hasPendingAsyncBookkeeping()) {
                logMtpStateFallback(stream, "propose_tokens_gpu_missing");
            }
            return false;
        }
        propose_slices.push_back(lastColumnAsFlat(gpu_t));
        if (next_seq_lengths) {
            torch::Tensor next_seq_len = state.next_seq_len_gpu;
            if (!next_seq_len.defined() || !next_seq_len.is_cuda()) {
                return false;
            }
            next_seq_lengths->push_back(std::move(next_seq_len));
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

}  // namespace

torch::Tensor MtpBatchStreamProcessor::collectDSparkPositionBases(const StreamGroups& stream_groups,
                                                                  TensorHolder&       host_holder) const {
    const int64_t position_factor    = static_cast<int64_t>(model_input_gatherer_config_.position_id_len_factor);
    const int64_t batch_size         = static_cast<int64_t>(stream_groups.size());
    const bool    needs_position_ids = model_input_gatherer_config_.has_positional_encoding
                                    || model_input_gatherer_config_.mm_position_ids_style != PositionIdsStyle::DEFAULT;
    if (!needs_position_ids || position_factor <= 0 || batch_size == 0) {
        return {};
    }

#if USING_CUDA
    const auto                  cuda_stream = at::cuda::getCurrentCUDAStream();
    std::vector<torch::Tensor>  sources;
    std::vector<const int32_t*> rows(batch_size, nullptr);
    torch::Tensor               host_positions;
    bool                        supported = true;
    int64_t                     row       = 0;
    for (const auto& stream : stream_groups.allStreams()) {
        const auto positions = stream->getNextPositionIdsGpu();
        if (positions.defined() && positions.is_cuda() && positions.scalar_type() == torch::kInt32
            && positions.numel() == position_factor) {
            if (!positions.is_contiguous() || positions.get_device() != cuda_stream.device_index()) {
                supported = false;
                break;
            }
            rows[row] = positions.data_ptr<int32_t>();
            sources.push_back(positions);
        } else {
            if (!host_positions.defined()) {
                host_positions = torch::zeros({batch_size, position_factor},
                                              torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
            }
            stream->generateNextPositionId(host_positions.data_ptr<int32_t>() + row * position_factor);
        }
        ++row;
    }
    if (supported) {
        if (host_positions.defined()) {
            auto uploaded = toCudaInt32(host_positions, host_holder);
            if (sources.empty()) {
                return uploaded;
            }
            for (int64_t i = 0; i < batch_size; ++i) {
                if (!rows[i]) {
                    rows[i] = uploaded.data_ptr<int32_t>() + i * position_factor;
                }
            }
            sources.push_back(uploaded);
        }
        auto bases = emptyInt32OnCuda({batch_size, position_factor});
        holdRoundHeadSources(sources, host_holder);
        invokeMtpPositionGather(rows, bases, cuda_stream.stream());
        return bases;
    }
#endif

    std::vector<torch::Tensor> base_positions;
    base_positions.reserve(batch_size);
    for (const auto& stream : stream_groups.allStreams()) {
        const auto& device_positions = stream->getNextPositionIdsGpu();
        if (device_positions.defined() && device_positions.is_cuda() && device_positions.scalar_type() == torch::kInt32
            && device_positions.numel() == position_factor) {
            base_positions.push_back(device_positions.reshape({1, position_factor}));
            continue;
        }

        auto host_positions =
            torch::zeros({position_factor}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
        stream->generateNextPositionId(host_positions.data_ptr<int32_t>());
        base_positions.push_back(toCudaInt32(host_positions, host_holder).reshape({1, position_factor}));
    }

    return torch::cat(base_positions, 0).reshape({batch_size, position_factor}).contiguous();
}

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

    const auto new_tokens_all =
        torch::empty({static_cast<int64_t>(stream_groups.totalSamplerBatchSizeOut()), 1}, torch::kInt32);
    std::vector<StreamSpecUpdateInfo> spec_update_infos;
    spec_update_infos.reserve(stream_groups.size());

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
    stream_groups.updateStreams(spec_update_infos, prefill_output.recorded_batch);

    RTP_LLM_LOG_DEBUG("dispatch prefill done");
    return absl::OkStatus();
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

    // sp_verify rows: specUpdate backfills kv_len/accept_len under the stream
    // lock (guarded by speculative_propose_step > 0), then the RecordedBatch
    // destructor submits.
    stream_groups.updateStreams(spec_update_infos, draft_prefill_output.recorded_batch);

    RTP_LLM_LOG_DEBUG("dispatch decode done");
    return absl::OkStatus();
}

absl::StatusOr<GptModelInputs> MtpBatchStreamProcessor::gatherDecodeModelInput(const StreamGroups& stream_groups,
                                                                               TensorHolder&       host_holder) const {
    // This processor publishes both page tables below, after choosing device
    // snapshots versus host rows. Other gather callers retain eager publication.
    // DSpark derives token/length/LM-index fields from one round state before
    // either forward or TP sync. Keep the unused gather placeholders on host.
    auto model_input = model_input_gatherer_->gather(stream_groups,
                                                     host_holder,
                                                     /*record_lengths=*/false,
                                                     /*defer_page_tables=*/true,
                                                     /*defer_token_metadata=*/is_dspark_);

    RTP_LLM_CHECK(model_input.ok());

    overlayMtpCacheSnapshots(stream_groups, model_input.value(), host_holder);
    // Empty decode rounds are valid after prefill and on non-leader TP ranks.
    // Their allocated [0, 4] history is defined, but torch::cat rejects an
    // empty tensor list; leave that empty history intact until TP sync/skip.
    if (model_input.value().engram_token_windows.defined() && model_input.value().engram_token_windows.numel() > 0) {
        std::vector<torch::Tensor> history;
        int64_t                    row = 0;
        for (const auto& stream : stream_groups.allStreams()) {
            auto state  = stream->getMtpAsyncDeviceState();
            auto window = state.engram_token_window_gpu;
            if (!window.defined()) {
                RTP_LLM_CHECK_WITH_INFO(!stream->hasMtpCacheSnapshot(), "MTP snapshot missing Engram history");
                window = model_input.value().engram_token_windows.narrow(0, row, stream->currentBatchSize());
            }
            history.push_back(toCudaInt32(window, host_holder));
            row += window.size(0);
        }
        const auto first = history.empty() ? torch::Tensor() : history.front();
        bool can_reuse = first.defined() && first.is_cuda() && first.scalar_type() == torch::kInt32 && first.dim() == 2
                         && first.size(1) == 4 && first.is_contiguous();
        int64_t rows = 0;
        for (const auto& window : history) {
            if (!can_reuse || window.device() != first.device() || window.scalar_type() != first.scalar_type()
                || window.dim() != 2 || window.size(1) != 4 || !window.is_contiguous()
                || window.storage().data_ptr().get() != first.storage().data_ptr().get()
                || window.data_ptr<int32_t>() != first.data_ptr<int32_t>() + rows * 4) {
                can_reuse = false;
                break;
            }
            rows += window.size(0);
        }
        if (can_reuse) {
            // Published history rows are immutable; preserve their shared span
            // instead of copying it back into an identical concatenation.
            model_input.value().engram_token_windows = first.as_strided({rows, 4}, {4, 1});
#if USING_CUDA
            c10::cuda::CUDACachingAllocator::recordStream(first.storage().data_ptr(), at::cuda::getCurrentCUDAStream());
#endif
        } else {
            model_input.value().engram_token_windows = torch::cat(history, 0);
        }
    }

    if (propose_step_ == 1 || is_block_draft_) {
        return model_input;
    }

    gatherHiddenStates(stream_groups, model_input.value());

    return model_input;
}

absl::Status
MtpBatchStreamProcessor::gatherLinearReplayInputs(const StreamGroups&                             stream_groups,
                                                  const CacheConfig&                              cache_config,
                                                  GptModelInputs&                                 model_input,
                                                  TensorHolder&                                   host_holder,
                                                  std::vector<GenerateStream::LinearReplayRound>& rounds) const {
    if (!cache_config.linear_replay.enabled()) {
        return absl::OkStatus();
    }
    const auto streams = stream_groups.allStreams();
    if (streams.empty()) {
        return absl::OkStatus();
    }
    const int64_t        batch  = static_cast<int64_t>(streams.size());
    const int64_t        groups = cache_config.groupNums();
    auto                 host   = LinearReplayInputs::allocateInactive(batch, groups, torch::kCPU, /*pin_memory=*/true);
    std::vector<int64_t> history_rows;
    std::vector<torch::Tensor> accepts;
    std::vector<torch::Tensor> anchors;
    std::vector<torch::Tensor> processed_lengths;
    rounds.clear();
    rounds.reserve(static_cast<size_t>(batch));
    int64_t row = 0;
    for (const auto& stream : streams) {
        if (stream->isFakeStream()) {
            rounds.emplace_back();
            ++row;
            continue;
        }
        if (stream->nextBatchSize() != 1) {
            return absl::InvalidArgumentError("MTP LINEAR replay requires one sequence per stream");
        }
        auto round_status = stream->prepareLinearReplayRound();
        if (!round_status.ok()) {
            return round_status.status();
        }
        auto round                                      = std::move(round_status.value());
        host.slot_ids.data_ptr<int32_t>()[row]          = round.lease->slot_id;
        host.history_log_banks.data_ptr<int32_t>()[row] = round.historyLogBank();
        if (round.previous_window) {
            const auto& previous = *round.previous_window;
            if (previous.device_ready) {
                previous.device_ready->block(cuda_graph::graphGetCurrentStream());
            }
            host.history_valid_lengths.data_ptr<int32_t>()[row] = previous.produced_steps;
            history_rows.push_back(row);
            accepts.push_back(previous.accept_len_gpu.reshape({1}));
            anchors.push_back(previous.anchor_block_ids_gpu);
            processed_lengths.push_back(previous.anchor_processed_len_gpu.reshape({1}));
        } else {
            const int32_t processed                                = std::max(0, stream->seqLength() - 1);
            host.anchor_processed_lengths.data_ptr<int32_t>()[row] = processed;
            host.init_kinds.data_ptr<int32_t>()[row]               = processed == 0 ? 2 : 1;
            if (processed > 0) {
                for (const int group_id : cache_config.linear_replay.group_ids) {
                    host.state_read_block_ids.data_ptr<int32_t>()[group_id * batch + row] =
                        round.initial_block_ids.at(static_cast<size_t>(group_id));
                }
            }
        }
        rounds.push_back(std::move(round));
        ++row;
    }
    auto replay = host;
    for (auto* tensor : replay.tensors()) {
        host_holder.hold_host(*tensor);
        *tensor = tensor->to(torch::kCUDA, /*non_blocking=*/true);
    }
    if (!history_rows.empty()) {
        auto rows_host = torch::empty({static_cast<int64_t>(history_rows.size())},
                                      torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true));
        std::copy(history_rows.begin(), history_rows.end(), rows_host.data_ptr<int64_t>());
        host_holder.hold_host(rows_host);
        auto rows     = rows_host.to(torch::kCUDA, /*non_blocking=*/true);
        auto accepted = torch::cat(accepts).to(torch::kInt32);
        replay.prev_accept_lengths.index_copy_(0, rows, accepted);
        replay.anchor_processed_lengths.index_copy_(0, rows, torch::cat(processed_lengths) + accepted);
        replay.state_read_block_ids.index_copy_(1, rows, torch::cat(anchors, 1));
    }
    auto block_ids = toCudaInt32(model_input.kv_cache_kernel_block_id, host_holder);
    if (block_ids.dim() == 2) {
        block_ids = block_ids.unsqueeze(0);
    }
    RTP_LLM_CHECK_WITH_INFO(block_ids.dim() == 3 && block_ids.size(0) == groups && block_ids.size(1) == batch,
                            "LINEAR replay requires a grouped [group,batch,block] table");
    const auto active_rows = replay.slot_ids >= 0;
    for (const int group_id : cache_config.linear_replay.group_ids) {
        const auto& group = cache_config.groups().at(static_cast<size_t>(group_id));
        RTP_LLM_CHECK_WITH_INFO(group.policy.group_type == CacheGroupType::LINEAR && group.seqSizePerBlock() > 0,
                                "LINEAR replay tag=%s has invalid geometry",
                                group.tag.c_str());
        const auto tail =
            torch::floor_divide(replay.anchor_processed_lengths, static_cast<int64_t>(group.seqSizePerBlock()))
                .to(torch::kInt64);
        const auto destination = block_ids.select(0, group_id).gather(1, tail.reshape({batch, 1})).squeeze(1);
        replay.active_block_ids.select(0, group_id)
            .copy_(torch::where(active_rows, destination, torch::full_like(destination, -1)));
    }
    model_input.linear_replay = std::move(replay);
    return absl::OkStatus();
}

void MtpBatchStreamProcessor::overlayMtpCacheSnapshots(const StreamGroups& stream_groups,
                                                       GptModelInputs&     model_input,
                                                       TensorHolder&       host_holder) const {
    struct SnapshotBucket {
        std::vector<torch::Tensor> physical_tables;
        std::vector<torch::Tensor> kernel_tables;
        std::vector<int64_t>       rows;
    };

    std::map<std::pair<int64_t, int64_t>, SnapshotBucket> buckets;
    int64_t                                               row = 0;
    for (const auto& stream : stream_groups.decodeStreams()) {
        const auto state        = stream->getMtpAsyncDeviceState();
        const bool use_snapshot = GenerateStream::hasMtpCacheSnapshot(state);
        if (use_snapshot) {
            RTP_LLM_CHECK_WITH_INFO(stream->maxBatchSize() == 1 && !stream->hasNumBeams(),
                                    "MTP cache snapshots require one non-beam sequence per stream, stream=%ld",
                                    stream->streamId());
            const auto& physical = state.next_kv_cache_block_id_gpu;
            const auto& kernel   = state.next_kv_cache_kernel_block_id_gpu;
            RTP_LLM_CHECK_WITH_INFO(physical.defined() && physical.is_cuda() && physical.scalar_type() == torch::kInt32
                                        && physical.dim() == 3 && physical.size(1) == 1 && kernel.defined()
                                        && kernel.is_cuda() && kernel.scalar_type() == torch::kInt32
                                        && kernel.dim() == 3 && kernel.size(1) == 1,
                                    "MTP cache snapshots require CUDA int32 [group,1,blocks] physical/kernel tensors");
            auto& bucket = buckets[{physical.size(2), kernel.size(2)}];
            // Keep the immutable device snapshots alive through the asynchronous
            // overlay copies below, without reading their mutable host rows.
            host_holder.hold(physical);
            host_holder.hold(kernel);
            bucket.physical_tables.push_back(physical);
            bucket.kernel_tables.push_back(kernel);
            bucket.rows.push_back(row);
        }
        row += use_snapshot ? 1 : stream->currentBatchSize();
    }

    if (buckets.empty()) {
        if (model_input.combo_tokens.defined() && model_input.combo_tokens.is_cuda()) {
            model_input.kv_cache_block_id        = toCudaInt32(model_input.kv_cache_block_id, host_holder);
            model_input.kv_cache_kernel_block_id = toCudaInt32(model_input.kv_cache_kernel_block_id, host_holder);
        }
        return;
    }
#if USING_CUDA
    const auto& physical_host = model_input.kv_cache_block_id;
    const auto& kernel_host   = model_input.kv_cache_kernel_block_id;
    if (physical_host.defined() && kernel_host.defined() && physical_host.dim() == 3 && kernel_host.dim() == 3) {
        std::vector<torch::Tensor> physical_rows(physical_host.size(1)), kernel_rows(kernel_host.size(1));
        for (const auto& [widths, bucket] : buckets) {
            (void)widths;
            for (size_t i = 0; i < bucket.rows.size(); ++i) {
                physical_rows.at(bucket.rows[i]) = bucket.physical_tables[i];
                kernel_rows.at(bucket.rows[i])   = bucket.kernel_tables[i];
            }
        }
        torch::Tensor physical, kernel;
        host_holder.hold(physical_host);
        host_holder.hold(kernel_host);
        if (tryMtpGatherPageSnapshots(physical_host,
                                      kernel_host,
                                      physical_rows,
                                      kernel_rows,
                                      physical,
                                      kernel,
                                      at::cuda::getCurrentCUDAStream().stream())) {
            model_input.kv_cache_block_id        = std::move(physical);
            model_input.kv_cache_kernel_block_id = std::move(kernel);
            return;
        }
    }
#endif
    if (stream_groups.totalContextBatchSize() == 0 && buckets.size() == 1) {
        const auto& [widths, bucket] = *buckets.begin();
        const auto& physical         = model_input.kv_cache_block_id;
        const auto& kernel           = model_input.kv_cache_kernel_block_id;
        bool        full_coverage = physical.defined() && kernel.defined() && physical.dim() == 3 && kernel.dim() == 3
                             && physical.size(1) == static_cast<int64_t>(bucket.rows.size())
                             && kernel.size(1) == physical.size(1) && physical.size(2) == widths.first
                             && kernel.size(2) == widths.second;
        for (size_t i = 0; full_coverage && i < bucket.rows.size(); ++i) {
            full_coverage = bucket.rows[i] == static_cast<int64_t>(i)
                            && bucket.physical_tables[i].size(0) == physical.size(0)
                            && bucket.kernel_tables[i].size(0) == kernel.size(0);
        }
        if (full_coverage) {
            RTP_LLM_PROFILE_SCOPE("mtp.page_tables_snapshot_concat");
            model_input.kv_cache_block_id        = torch::cat(bucket.physical_tables, 1);
            model_input.kv_cache_kernel_block_id = torch::cat(bucket.kernel_tables, 1);
            return;
        }
    }
#if USING_CUDA
    // Assemble each row directly from its immutable snapshot, retaining the
    // original host suffix (and whole host rows for newly admitted requests).
    // Widths and batch size need not match between snapshots.
    auto can_assemble = [](const torch::Tensor& table) {
        return table.defined() && table.is_pinned() && table.scalar_type() == torch::kInt32 && table.dim() == 3
               && table.stride(2) == 1;
    };
    auto contiguous_columns = [](const auto& tables) {
        return std::all_of(tables.begin(), tables.end(), [](const auto& table) { return table.stride(2) == 1; });
    };
    bool compatible_layout = true;
    for (const auto& [widths, bucket] : buckets) {
        compatible_layout &= contiguous_columns(bucket.physical_tables) && contiguous_columns(bucket.kernel_tables);
    }
    if (compatible_layout && can_assemble(model_input.kv_cache_block_id)
        && can_assemble(model_input.kv_cache_kernel_block_id)) {
        RTP_LLM_PROFILE_SCOPE("mtp.page_tables_snapshot_gather");
        auto assemble = [&](const torch::Tensor& host, bool physical) {
            std::vector<torch::Tensor> snapshots(host.size(1));
            for (const auto& [widths, bucket] : buckets) {
                const auto& tables = physical ? bucket.physical_tables : bucket.kernel_tables;
                for (size_t i = 0; i < bucket.rows.size(); ++i) {
                    snapshots.at(bucket.rows[i]) = tables[i];
                }
            }
            auto destination = torch::empty(host.sizes(), host.options().device(torch::kCUDA).pinned_memory(false));
            host_holder.hold(host);
            FusedStridedCopyParams copies;
            auto                   copy = [&](const torch::Tensor& source,
                            int64_t              row,
                            int64_t              column,
                            int64_t              width,
                            int64_t              source_offset = 0) {
                if (width == 0) {
                    return;
                }
                if (copies.num_copies == MAX_FUSED_STRIDED_COPIES) {
                    fusedStridedCopy(copies);
                    copies.clear();
                }
                copies.add(source.data_ptr<int32_t>() + source_offset,
                           destination.data_ptr<int32_t>() + row * destination.stride(1) + column,
                           host.size(0),
                           width * sizeof(int32_t),
                           source.stride(0) * sizeof(int32_t),
                           destination.stride(0) * sizeof(int32_t));
            };
            for (int64_t row = 0; row < host.size(1); ++row) {
                const auto&   snapshot = snapshots[row];
                const int64_t width    = snapshot.defined() ? snapshot.size(2) : 0;
                RTP_LLM_CHECK_WITH_INFO(
                    !snapshot.defined()
                        || (snapshot.size(0) == host.size(0) && width <= host.size(2) && snapshot.stride(2) == 1),
                    "MTP snapshot group/width/stride mismatch");
                if (snapshot.defined()) {
                    copy(snapshot, row, 0, width);
                }
                if (width < host.size(2)) {
                    copy(host, row, width, host.size(2) - width, row * host.stride(1) + width);
                }
            }
            fusedStridedCopy(copies);
            // Kernel reads need the same pinned-allocation reuse protection as async H2D copies.
            at::cuda::CachingHostAllocator_recordEvent(
                host.data_ptr(), host.storage().data_ptr().get_context(), c10::cuda::getCurrentCUDAStream());
            return destination;
        };
        model_input.kv_cache_block_id        = assemble(model_input.kv_cache_block_id, true);
        model_input.kv_cache_kernel_block_id = assemble(model_input.kv_cache_kernel_block_id, false);
        return;
    }
#endif
    // Generic gathering produces pinned host tables. Move the complete mixed
    // batch once, preserving freshly admitted host rows, then replace only the
    // steady rows with their device snapshots. TensorHolder keeps the pinned
    // sources alive until the non-blocking copies complete.
    model_input.kv_cache_block_id        = toCudaInt32(model_input.kv_cache_block_id, host_holder);
    model_input.kv_cache_kernel_block_id = toCudaInt32(model_input.kv_cache_kernel_block_id, host_holder);
    RTP_LLM_CHECK_WITH_INFO(
        model_input.kv_cache_block_id.defined() && model_input.kv_cache_block_id.is_cuda()
            && model_input.kv_cache_block_id.scalar_type() == torch::kInt32 && model_input.kv_cache_block_id.dim() == 3
            && model_input.kv_cache_kernel_block_id.defined() && model_input.kv_cache_kernel_block_id.is_cuda()
            && model_input.kv_cache_kernel_block_id.scalar_type() == torch::kInt32
            && model_input.kv_cache_kernel_block_id.dim() == 3,
        "MTP cache snapshot overlay requires physical and kernel CUDA int32 destinations "
        "[group,batch,blocks]");

    auto overlay =
        [](torch::Tensor& destination, const std::vector<torch::Tensor>& sources, const std::vector<int64_t>& rows) {
            auto source = torch::cat(sources, 1);
            RTP_LLM_CHECK_WITH_INFO(source.size(0) == destination.size(0),
                                    "MTP cache snapshot group mismatch: source=%ld destination=%ld",
                                    source.size(0),
                                    destination.size(0));
            RTP_LLM_CHECK_WITH_INFO(source.size(2) <= destination.size(2),
                                    "MTP cache snapshot exceeds destination width: source=%ld destination=%ld",
                                    source.size(2),
                                    destination.size(2));
            const int64_t copy_width  = source.size(2);
            auto          row_indices = torch::tensor(rows, torch::TensorOptions().dtype(torch::kInt64))
                                   .to(destination.device(), /*non_blocking=*/true);
            for (int64_t group_id = 0; group_id < source.size(0); ++group_id) {
                // Generic gathering leaves every steady row empty. Replay
                // groups also need their canonical pages from this snapshot;
                // dispatch excludes them from the legacy LINEAR permutation.
                destination.select(0, group_id)
                    .narrow(1, 0, copy_width)
                    .index_copy_(0, row_indices, source.select(0, group_id));
            }
        };

    for (auto& [widths, bucket] : buckets) {
        (void)widths;
        overlay(model_input.kv_cache_block_id, bucket.physical_tables, bucket.rows);
        overlay(model_input.kv_cache_kernel_block_id, bucket.kernel_tables, bucket.rows);
    }
}

absl::StatusOr<SamplerInputs> MtpBatchStreamProcessor::gatherSpecSamplerInput(const StreamGroups&    stream_groups,
                                                                              const GptModelOutputs& model_output,
                                                                              const torch::Tensor&   draft_token_ids,
                                                                              bool has_draft_to_target_mapping) const {
    RTP_LLM_PROFILE_SCOPE("mtp_batch_stream_processor.gather_spec_sampler_input");
    RTP_LLM_CHECK(!stream_groups.empty());
    auto all_streams = stream_groups.allStreams();
    for (const auto& stream : all_streams) {
        RTP_LLM_CHECK_WITH_INFO(stream->maxBatchSize() == 1, "stream tile num must be 1 in ScoreExecutor");
    }
    const auto gamma            = static_cast<int64_t>(propose_step_);
    const auto batch_size       = static_cast<int64_t>(stream_groups.size());
    const auto total_batch_size = batch_size * (gamma + 1);
    auto       sampler_inputs =
        allocateSamplerInputs(stream_groups, total_batch_size, total_batch_size, propose_step_, false);
    fillSamplerCommonInputs(sampler_inputs, all_streams, true, propose_step_);

    RTP_LLM_CHECK_WITH_INFO(model_output.logits.dim() == 2
                                && model_output.logits.size(1) >= static_cast<int64_t>(vocab_size_),
                            "MTP target logits width %ld is smaller than vocab size %zu",
                            model_output.logits.dim() == 2 ? model_output.logits.size(1) : -1,
                            vocab_size_);
    RTP_LLM_CHECK_WITH_INFO(draft_token_ids.defined() && draft_token_ids.scalar_type() == torch::kInt32
                                && draft_token_ids.dim() == 2 && draft_token_ids.size(0) == batch_size
                                && draft_token_ids.size(1) == gamma,
                            "MTP verify draft tokens must be int32 [B,gamma]");
    for (const auto& stream : all_streams) {
        RTP_LLM_CHECK_WITH_INFO(
            static_cast<int64_t>(stream->seqLength()) + gamma <= static_cast<int64_t>(sampler_inputs.step + 1),
            "MTP verify sampler history exceeds its allocated width: seq_len=%ld gamma=%zu step=%zu",
            static_cast<int64_t>(stream->seqLength()),
            propose_step_,
            sampler_inputs.step);
    }
    sampler_inputs.vocab_size = vocab_size_;
    sampler_inputs.logits     = model_output.logits.narrow(1, 0, static_cast<int64_t>(vocab_size_));
    if (stream_groups.needReturnLogProbs()) {
        // Masks, penalties and temperature must not mutate the raw target
        // snapshot consumed after acceptance by compact logprob finalization.
        sampler_inputs.logits = sampler_inputs.logits.clone();
    }
    // Only the request may truncate the target distribution; draft caps affect acceptance only.
    sampler_inputs.force_topk                = 0;
    sampler_inputs.skip_logits_probs_restore = true;
    // Rejection needs the target distribution even without a public probability request.
    sampler_inputs.probability_output =
        has_draft_to_target_mapping ? SamplerProbabilityOutput::DENSE : SamplerProbabilityOutput::DISTRIBUTION;

    // One immutable pinned history row per request. The pinned allocator keeps
    // each snapshot alive through its asynchronous copy; no per-row replication.
    const auto gather_history = [&] {
        auto    history = torch::empty({batch_size, static_cast<int64_t>(sampler_inputs.step + 1)},
                                    torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
        int64_t row     = 0;
        for (const auto& stream : all_streams) {
            copyScoreSamplerTokenIds(history, stream->completeTokenIds(), row, stream->seqLength());
            RTP_LLM_LOG_DEBUG("stream [%s], sampler inputs token ids = [%s]",
                              stream->streamLogTag().c_str(),
                              tensorDebugStringWithData<int32_t>(history.narrow(0, row, 1)).c_str());
            ++row;
        }
        return history;
    };
    if (NormalSamplerInputGatherer::anyPenaltyRowActive(sampler_inputs)) {
        sampler_inputs.token_ids = expandSpecSamplerTokenIds(
            gather_history(), draft_token_ids, sampler_inputs.sequence_lengths, sampler_inputs.logits.device());
    }
    return sampler_inputs;
}

void MtpBatchStreamProcessor::updateProposeTokens(const StreamGroups&                stream_groups,
                                                  const MergedOutput&                draft_prefill_output,
                                                  std::vector<StreamSpecUpdateInfo>& spec_update_infos) const {
    // Prefer per-stream GPU slices and avoid D2H/CPU loops.
    // The CPU draft_tokens stays undefined unless CPU/PD-disagg still needs it.
    const auto& propose_token_ids = draft_prefill_output.sampler_output.token_ids;
    if (!propose_token_ids.defined()) {
        // DSpARK commit-only dispatches explicitly invalidate proposal state.
        // Traditional MTP PD partial updates omit this tensor to preserve the
        // proposal received at handoff.
        if (is_block_draft_) {
            for (auto& update_info : spec_update_infos) {
                update_info.draft_token_gpu = torch::Tensor();
            }
        }
        return;
    }

    const bool         on_gpu       = propose_token_ids.is_cuda();
    const int          token_stride = propose_token_ids.size(1);
    const torch::Dtype dtype        = propose_token_ids.scalar_type();

    // TODO(async): lazy CPU mirror is only built when at least one stream
    // needs the CPU draft_tokens. Remove after downstream paths consume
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
        } else {
            // A CPU proposal supersedes any previous GPU mirror. Store an
            // explicit undefined Tensor so specUpdate clears the mirror and
            // readers fall back to the freshly updated CPU draft token.
            spec_update_infos[stream_idx].draft_token_gpu = torch::Tensor();
        }

        // Fill the CPU tensor only when the tensor is CPU or PD-disagg needs
        // the gRPC-visible one-step MTP proposal. PDFUSION consumes
        // draft_token_gpu and keeps this undefined, so ensure_cpu_mirror() stays
        // lazy. DSpARK never reaches this path for commit-only dispatches.
        const bool need_cpu_int = !on_gpu || stream->queryPdSep();
        if (need_cpu_int) {
            const auto& cpu_ids = ensure_cpu_mirror();
            int         propose_token =
                (dtype == torch::kLong) ?
                            static_cast<int>(cpu_ids.data_ptr<int64_t>()[batch_idx_out * token_stride + token_stride - 1]) :
                            cpu_ids.data_ptr<int32_t>()[batch_idx_out * token_stride + token_stride - 1];
            spec_update_infos[stream_idx].draft_tokens =
                propose_token >= 0 ? torch::tensor({propose_token}, torch::kInt32) : torch::Tensor();
        } else {
            spec_update_infos[stream_idx].draft_tokens = torch::Tensor();
        }

        batch_idx_in += cur_batch_size;
        batch_idx_out += next_batch_size;
        stream_idx++;
    }
}

void MtpBatchStreamProcessor::prepareDecodeDraftModelInput(const StreamGroups& stream_groups,
                                                           GptModelInputs&     model_input,
                                                           TensorHolder&       host_holder) {
    model_input.is_draft_extend = false;
    const size_t batch_size     = stream_groups.size();
    if (batch_size == 0) {
        model_input.combo_tokens      = emptyInt32OnCuda({0});
        model_input.input_lengths     = emptyInt32OnCuda({0});
        model_input.sequence_lengths  = emptyInt32OnCuda({0});
        model_input.prefix_lengths    = emptyInt32OnCuda({0});
        model_input.lm_output_indexes = emptyInt32OnCuda({0});
        return;
    }

    const auto streams          = stream_groups.allStreams();
    const bool device_positions = std::any_of(streams.begin(), streams.end(), [](const auto& stream) {
        return stream->hasMtpCacheSnapshot() || stream->hasPendingAsyncBookkeeping();
    });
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
            // next_seq_len includes the carried target token. Shifted
            // draft KV and target verification both resume at length - 1;
            // explicit rotary position IDs are managed separately.
            auto committed_len           = torch::cat(sequence_lengths_gpu, 0);
            model_input.sequence_lengths = committedLenToDraftDecodePosition(committed_len, host_holder);
            model_input.prefix_lengths   = model_input.sequence_lengths;
            model_input.input_lengths    = toCudaInt32(model_input.input_lengths, host_holder);
            if (device_positions) {
                expandTargetVerifyPositionIds(stream_groups, model_input, model_input.prefix_lengths, 1);
            }
            return;
        }
    }

    // Mixed admission keeps each steady row on device; only idle fresh rows
    // may read the host token buffer and the generic gatherer's host length.
    const bool has_device_row = std::any_of(streams.begin(), streams.end(), [](const auto& stream) {
        const auto state = stream->getMtpAsyncDeviceState();
        return stream->hasMtpCacheSnapshot()
               || (state.propose_tokens_gpu.defined() && state.propose_tokens_gpu.is_cuda());
    });
    if (has_device_row) {
        std::vector<torch::Tensor> proposals, prefixes;
        int64_t                    row = 0;
        for (const auto& stream : streams) {
            const auto state = stream->getMtpAsyncDeviceState();
            if (state.propose_tokens_gpu.defined() && state.propose_tokens_gpu.is_cuda()
                && state.next_seq_len_gpu.defined() && state.next_seq_len_gpu.is_cuda()) {
                proposals.push_back(lastColumnAsFlat(state.propose_tokens_gpu));
                prefixes.push_back((state.next_seq_len_gpu.reshape({1}) - 1).to(torch::kInt32));
            } else {
                RTP_LLM_CHECK_WITH_INFO(!stream->hasPendingAsyncBookkeeping() && !stream->hasMtpCacheSnapshot(),
                                        "pending MTP draft requires published proposals and lengths");
                // Idle rows may publish only a proposal, even with device state disabled.
                auto proposal = state.propose_tokens_gpu.defined() && state.propose_tokens_gpu.is_cuda() ?
                                    lastColumnAsFlat(state.propose_tokens_gpu) :
                                    pickOneStepDraftToken(stream);
                proposals.push_back(toCudaInt32(proposal, host_holder));
                prefixes.push_back(toCudaInt32(model_input.sequence_lengths.narrow(0, row, 1), host_holder));
            }
            ++row;
        }
        model_input.combo_tokens      = torch::cat(proposals).to(torch::kInt32);
        model_input.sequence_lengths  = torch::cat(prefixes).contiguous();
        model_input.prefix_lengths    = model_input.sequence_lengths;
        model_input.input_lengths     = toCudaInt32(model_input.input_lengths, host_holder);
        model_input.lm_output_indexes = makeCudaInt32Range(batch_size);
        if (device_positions) {
            expandTargetVerifyPositionIds(stream_groups, model_input, model_input.prefix_lengths, 1);
        }
        return;
    }

    for (const auto& stream : streams) {
        RTP_LLM_CHECK_WITH_INFO(!stream->hasPendingAsyncBookkeeping(),
                                "pending MTP draft requires published device state");
    }
    std::vector<torch::Tensor> propose_slices_gpu;
    if (legacyGpuProposePathEnabled(batch_size)
        && collectLegacyProposeSlices(stream_groups.allStreams(), propose_slices_gpu)) {
        auto combo_tokens_gpu         = torch::cat(propose_slices_gpu, 0).to(torch::kInt32);
        model_input.combo_tokens      = std::move(combo_tokens_gpu);
        model_input.lm_output_indexes = makeCudaInt32Range(model_input.combo_tokens.numel());
        model_input.input_lengths     = toCudaInt32(model_input.input_lengths, host_holder);
        auto target_prefix_lengths    = toCudaInt32(model_input.sequence_lengths, host_holder);
        model_input.prefix_lengths    = target_prefix_lengths;
        model_input.sequence_lengths  = normalDecodePositionToDraftDecodePosition(target_prefix_lengths, host_holder);
        return;
    }

    int  batch_idx    = 0;
    auto combo_tokens = torch::empty({(int64_t)batch_size}, torch::kInt32).pin_memory();

    for (const auto& stream : stream_groups.allStreams()) {
        int propose_token                       = stream->getSPOutputBuffer()->tokens.data_ptr<int>()[1];
        combo_tokens.data_ptr<int>()[batch_idx] = propose_token;
        batch_idx++;
    }

    model_input.combo_tokens      = toCudaInt32(combo_tokens, host_holder);
    model_input.input_lengths     = toCudaInt32(model_input.input_lengths, host_holder);
    auto target_prefix_lengths    = toCudaInt32(model_input.sequence_lengths, host_holder);
    model_input.prefix_lengths    = target_prefix_lengths;
    model_input.sequence_lengths  = normalDecodePositionToDraftDecodePosition(target_prefix_lengths, host_holder);
    model_input.lm_output_indexes = makeCudaInt32Range(static_cast<int64_t>(batch_size));
}

bool MtpBatchStreamProcessor::gatherMtpDecodeModelInputFromDeviceState(const StreamGroups& stream_groups,
                                                                       GptModelInputs&     model_input,
                                                                       TensorHolder&       host_holder) const {
    if (!useMtpDeviceState()) {
        return false;
    }
    const size_t batch_size = stream_groups.size();
    if (batch_size == 0) {
        return false;
    }
    const auto                                       all_streams = stream_groups.allStreams();
    std::vector<GenerateStream::MtpAsyncDeviceState> states;
    states.reserve(batch_size);
    bool any_device_state = false;
    for (const auto& stream : all_streams) {
        const auto state = stream->getMtpAsyncDeviceState();
        if (const char* reason = missingMtpStateReason(state)) {
            RTP_LLM_CHECK_WITH_INFO(!stream->hasPendingAsyncBookkeeping() && !stream->hasMtpCacheSnapshot(),
                                    "pending MTP state is incomplete: %s",
                                    reason);
            logMtpStateFallback(stream, reason);
        } else {
            any_device_state = true;
        }
        states.push_back(state);
    }
    if (!any_device_state) {
        return false;
    }
    g_mtp_device_state_success_count.fetch_add(1, std::memory_order_relaxed);

#if USING_CUDA
    // The non-DSpARK one-step path has the same per-request anchor gather.
    // Keep its pair/metadata contract while replacing the O(batch) launches.
    const auto                   cuda_stream = at::cuda::getCurrentCUDAStream();
    std::vector<MtpRoundHeadRow> rows;
    std::vector<torch::Tensor>   sources;
    std::vector<torch::Tensor>   proposals;
    rows.reserve(batch_size);
    sources.reserve(3 * batch_size);
    proposals.reserve(batch_size);
    for (const auto& state : states) {
        MtpRoundHeadRow row;
        if (!acceptedTokenRow(state, cuda_stream.device_index(), row)
            || !isRoundHeadCudaInt32(state.next_seq_len_gpu, cuda_stream.device_index())
            || state.next_seq_len_gpu.numel() != 1) {
            break;
        }
        row.sequence      = state.next_seq_len_gpu.data_ptr<int32_t>();
        row.sequence_bias = -1;
        rows.push_back(row);
        sources.insert(sources.end(), {state.accept_tokens_gpu, state.accept_len_gpu, state.next_seq_len_gpu});
        proposals.push_back(lastColumnAsFlat(state.propose_tokens_gpu));
    }
    if (rows.size() == batch_size) {
        auto anchors  = emptyInt32OnCuda({static_cast<int64_t>(batch_size)});
        auto prefixes = emptyInt32OnCuda({static_cast<int64_t>(batch_size)});
        auto tokens   = emptyInt32OnCuda({static_cast<int64_t>(batch_size)});
        holdRoundHeadSources(sources, host_holder);
        invokeMtpDSparkRoundHeadPrepare(rows, anchors, prefixes, tokens, 1, 0, cuda_stream.stream());
        auto proposed              = torch::cat(proposals, 0).to(torch::kInt32);
        model_input.prefix_lengths = std::move(prefixes);
        expandTargetVerifyPositionIds(stream_groups, model_input, model_input.prefix_lengths);
        setVerifyPairInputs(
            model_input, interleaveTokenPairs(tokens, proposed), batch_size, propose_step_ + 1, host_holder);
        return true;
    }
#endif

    std::vector<torch::Tensor> target_last_slices_gpu;
    std::vector<torch::Tensor> propose_slices_gpu;
    std::vector<torch::Tensor> next_seq_len_slices_gpu;
    target_last_slices_gpu.reserve(batch_size);
    propose_slices_gpu.reserve(batch_size);
    next_seq_len_slices_gpu.reserve(batch_size);

    size_t row = 0;
    for (const auto& stream : all_streams) {
        const auto& state = states[row];
        if (missingMtpStateReason(state)) {
            target_last_slices_gpu.push_back(toCudaInt32(pickOneStepTargetLastToken(stream), host_holder));
            propose_slices_gpu.push_back(toCudaInt32(pickOneStepDraftToken(stream), host_holder));
            next_seq_len_slices_gpu.push_back(toCudaInt32(model_input.sequence_lengths.narrow(0, row, 1), host_holder)
                                              + 1);
            ++row;
            continue;
        }
        const auto& accept_tokens  = state.accept_tokens_gpu;   // [1, propose+1]
        const auto& accept_len     = state.accept_len_gpu;      // [1]
        const auto& propose_tokens = state.propose_tokens_gpu;  // [1, token_stride]
        const auto& next_seq_len   = state.next_seq_len_gpu;    // [1]

        auto idx_t       = (accept_len - 1).to(torch::kLong);
        auto target_last = accept_tokens.squeeze(0).index_select(/*dim=*/0, idx_t);

        target_last_slices_gpu.push_back(target_last);
        propose_slices_gpu.push_back(lastColumnAsFlat(propose_tokens));
        next_seq_len_slices_gpu.push_back(next_seq_len);
        ++row;
    }

    auto target_last_gpu         = torch::cat(target_last_slices_gpu, 0).to(torch::kInt32);
    auto propose_gpu             = torch::cat(propose_slices_gpu, 0).to(torch::kInt32);
    auto pair_gpu                = interleaveTokenPairs(target_last_gpu, propose_gpu);
    auto next_seq_len_gpu_concat = torch::cat(next_seq_len_slices_gpu, 0);

    model_input.prefix_lengths = (next_seq_len_gpu_concat - 1).to(torch::kInt32);
    // The device-state fast path returns directly from
    // prepareOneStepSpecDecodeModelInput. Expand the per-stream position here
    // so the two target-verify token rows also carry two position rows (three
    // components per row for Qwen MRoPE).
    expandTargetVerifyPositionIds(stream_groups, model_input, model_input.prefix_lengths);
    setVerifyPairInputs(model_input, std::move(pair_gpu), batch_size, propose_step_ + 1, host_holder);
    return true;
}

void MtpBatchStreamProcessor::prepareOneStepSpecDecodeModelInput(const StreamGroups& stream_groups,
                                                                 GptModelInputs&     model_input,
                                                                 TensorHolder&       host_holder) {
    model_input.is_draft_extend = false;
    const size_t batch_size     = stream_groups.size();
    if (batch_size == 0) {
        return;
    }

    if (gatherMtpDecodeModelInputFromDeviceState(stream_groups, model_input, host_holder)) {
        return;
    }

    for (const auto& stream : stream_groups.allStreams()) {
        RTP_LLM_CHECK_WITH_INFO(!stream->hasPendingAsyncBookkeeping(),
                                "pending one-step MTP requires published device state");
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

    expandTargetVerifyPositionIds(stream_groups, model_input);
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
    /** The MTP model-input contract requires CUDA sequence lengths. */
    model_input.sequence_lengths = toCudaInt32(model_input.sequence_lengths, host_holder);
    mtp::advanceDraftInput(model_input, model_output.all_hidden_states, draft_token_ids);
}

void rebuildShiftedMultimodalInputsForDraftPrefill(const StreamGroups& stream_groups,
                                                   GptModelInputs&     model_input,
                                                   TensorHolder&       host_holder,
                                                   bool                prefer_cuda_features) {
    const auto all_streams = stream_groups.allStreams();
    int64_t    total_tokens = 0;
    for (const auto& stream : all_streams) {
        const int64_t chunk_len = stream->isContextStream() ?
                                      static_cast<int64_t>(stream->contextLength()) :
                                      static_cast<int64_t>(stream->currentExecuteTokens(0).size());
        total_tokens += static_cast<int64_t>(stream->nextBatchSize()) * chunk_len;
    }
    if (model_input.combo_tokens.defined()) {
        RTP_LLM_CHECK_WITH_INFO(model_input.combo_tokens.numel() == total_tokens,
                                "MTP draft shifted multimodal token count mismatch: combo=%ld streams=%ld",
                                model_input.combo_tokens.numel(),
                                total_tokens);
    }

    const bool mask_was_defined = model_input.text_tokens_mask.defined() && model_input.text_tokens_mask.numel() > 0;
    const bool mask_was_cuda    = model_input.text_tokens_mask.defined() && model_input.text_tokens_mask.is_cuda();
    const bool locs_was_cuda    = model_input.mm_features_locs.defined() && model_input.mm_features_locs.is_cuda();
    const bool spans_was_defined = model_input.mm_features_spans.defined();
    const bool spans_was_cuda    = spans_was_defined && model_input.mm_features_spans.is_cuda();
    const c10::Device mask_device  = mask_was_cuda ? model_input.text_tokens_mask.device() : torch::Device(torch::kCPU);
    const c10::Device locs_device  = locs_was_cuda ? model_input.mm_features_locs.device() : torch::Device(torch::kCPU);
    const c10::Device spans_device = spans_was_cuda ? model_input.mm_features_spans.device() : torch::Device(torch::kCPU);

    const auto    pinned_i32 = torch::TensorOptions(torch::kInt32).pinned_memory(true);
    const auto    pinned_i64 = torch::TensorOptions(torch::kInt64).pinned_memory(true);
    torch::Tensor shifted_mask_cpu;
    int32_t*      shifted_mask_ptr = nullptr;
    if (mask_was_defined && total_tokens > 0) {
        shifted_mask_cpu = torch::ones({total_tokens}, pinned_i32);
        shifted_mask_ptr = shifted_mask_cpu.data_ptr<int32_t>();
    }

    std::vector<torch::Tensor> shifted_features;
    std::vector<torch::Tensor> shifted_extra_input;
    std::vector<int32_t>       shifted_locs;
    std::vector<int64_t>       shifted_spans;

    int64_t token_offset    = 0;
    int64_t prefill_req_idx = 0;
    for (const auto& stream : all_streams) {
        const bool    is_context  = stream->isContextStream();
        const int64_t chunk_start = stream->prefixLength();
        const int64_t chunk_len   = is_context ? static_cast<int64_t>(stream->contextLength()) :
                                                 static_cast<int64_t>(stream->currentExecuteTokens(0).size());
        const int64_t chunk_end   = chunk_start + chunk_len;
        const bool    middle      = is_context && stream->isMiddleChunk();

        for (int stream_row = 0; stream_row < stream->nextBatchSize(); ++stream_row) {
            if (is_context) {
                const int64_t win_start = chunk_start + 1;
                const int64_t win_end   = middle ? (chunk_end + 1) : chunk_end;
                if (shifted_mask_ptr != nullptr && win_end > win_start) {
                    const auto gen_input = stream->generateInput();
                    if (gen_input && gen_input->text_tokens_mask) {
                        const auto& raw_mask = gen_input->text_tokens_mask.value();
                        RTP_LLM_CHECK_WITH_INFO(raw_mask.scalar_type() == torch::kInt32,
                                                "MTP draft text_tokens_mask must be int32, got %s",
                                                c10::toString(raw_mask.scalar_type()));
                        auto          mask = (raw_mask.is_cpu() && raw_mask.is_contiguous()) ?
                                                 raw_mask :
                                                 raw_mask.cpu().contiguous();
                        const int64_t total         = mask.numel();
                        const int64_t clamped_start = std::clamp<int64_t>(win_start, 0, total);
                        const int64_t clamped_end   = std::clamp<int64_t>(win_end, clamped_start, total);
                        const int64_t slice_size    = clamped_end - clamped_start;
                        RTP_LLM_CHECK_WITH_INFO(
                            slice_size <= win_end - win_start && token_offset + slice_size <= total_tokens,
                            "MTP draft text_tokens_mask slice size %ld exceeds window %ld for stream %ld",
                            slice_size,
                            win_end - win_start,
                            stream->streamId());
                        if (slice_size > 0) {
                            const auto* data = mask.data_ptr<int32_t>();
                            std::memcpy(
                                shifted_mask_ptr + token_offset, data + clamped_start, slice_size * sizeof(int32_t));
                        }
                    }
                }

                const auto    mm_features    = stream->multimodalFeatures();
                const auto    mm_locs        = stream->multimodalLocations();
                const auto    mm_extra_input = stream->multimodalExtraInput();
                if (!mm_features.empty() && mm_locs.defined() && win_end > win_start) {
                    RTP_LLM_CHECK_WITH_INFO(mm_locs.scalar_type() == torch::kInt32,
                                            "mm_locs must be int32, got %s",
                                            c10::toString(mm_locs.scalar_type()));
                    RTP_LLM_CHECK_WITH_INFO(mm_locs.numel() == static_cast<int64_t>(mm_features.size()),
                                            "mm_locs count %ld != mm_features count %zu for stream %ld",
                                            mm_locs.numel(),
                                            mm_features.size(),
                                            stream->streamId());
                    RTP_LLM_CHECK_WITH_INFO(mm_extra_input.empty() || mm_extra_input.size() == mm_features.size(),
                                            "mm_extra_input count %zu != mm_features count %zu for stream %ld",
                                            mm_extra_input.size(),
                                            mm_features.size(),
                                            stream->streamId());
                    auto        mm_locs_cpu = (mm_locs.is_cpu() && mm_locs.is_contiguous()) ?
                                                  mm_locs :
                                                  mm_locs.cpu().contiguous();
                    const auto* mm_locs_data = mm_locs_cpu.data_ptr<int32_t>();
                    if (mm_locs_cpu.numel() > 1) {
                        RTP_LLM_CHECK_WITH_INFO(std::is_sorted(mm_locs_data, mm_locs_data + mm_locs_cpu.numel()),
                                                "mm_locs must be sorted in ascending order for draft chunk shift");
                    }
                    for (int i = 0; i < static_cast<int>(mm_features.size()); ++i) {
                        const auto& mm_feature = mm_features[i];
                        RTP_LLM_CHECK_WITH_INFO(mm_feature.dim() >= 1,
                                                "mm_feature[%d] must have at least 1 dim for stream %ld",
                                                i,
                                                stream->streamId());
                        const int64_t feature_len   = mm_feature.size(0);
                        const int64_t feature_loc   = mm_locs_data[i];
                        RTP_LLM_CHECK_WITH_INFO(feature_loc >= 0,
                                                "mm_locs[%d]=%ld must be non-negative for stream %ld",
                                                i,
                                                feature_loc,
                                                stream->streamId());
                        const int64_t feature_end   = feature_loc + feature_len;
                        const int64_t overlap_start = std::max<int64_t>(feature_loc, win_start);
                        const int64_t overlap_end   = std::min<int64_t>(feature_end, win_end);
                        if (overlap_start >= overlap_end) {
                            continue;
                        }
                        const int64_t slice_start     = overlap_start - feature_loc;
                        const int64_t slice_end       = overlap_end - feature_loc;
                        RTP_LLM_CHECK_WITH_INFO(slice_start >= 0 && slice_start <= slice_end && slice_end <= feature_len,
                                                "mm_feature slice [%ld,%ld) out of bounds [0,%ld) for stream %ld",
                                                slice_start,
                                                slice_end,
                                                feature_len,
                                                stream->streamId());
                        auto          current_feature = mm_feature.slice(0, slice_start, slice_end).contiguous();
                        if (!current_feature.is_cuda() && prefer_cuda_features) {
                            host_holder.hold_host(current_feature);
                            shifted_features.emplace_back(current_feature.to(torch::kCUDA, /*non_blocking=*/true));
                        } else {
                            if (!current_feature.is_cuda()) {
                                host_holder.hold_host(current_feature);
                            }
                            shifted_features.emplace_back(std::move(current_feature));
                        }
                        shifted_locs.push_back(static_cast<int32_t>(token_offset + (overlap_start - win_start)));
                        shifted_spans.push_back(prefill_req_idx);
                        shifted_spans.push_back(feature_loc);
                        shifted_spans.push_back(feature_end);

                        if (!mm_extra_input.empty()) {
                            auto current_extra_input =
                                sliceMultimodalExtraInput(mm_extra_input[i], mm_feature, slice_start, slice_end);
                            if (!current_extra_input.is_cuda() && prefer_cuda_features) {
                                host_holder.hold_host(current_extra_input);
                                shifted_extra_input.emplace_back(
                                    current_extra_input.to(torch::kCUDA, /*non_blocking=*/true));
                            } else {
                                if (!current_extra_input.is_cuda()) {
                                    host_holder.hold_host(current_extra_input);
                                }
                                shifted_extra_input.emplace_back(std::move(current_extra_input));
                            }
                        }
                    }
                }
                ++prefill_req_idx;
            }
            token_offset += chunk_len;
        }
    }

    if (shifted_mask_cpu.defined()) {
        if (mask_was_cuda) {
            host_holder.hold_host(shifted_mask_cpu);
            model_input.text_tokens_mask = shifted_mask_cpu.to(mask_device, /*non_blocking=*/true);
        } else {
            host_holder.hold_host(shifted_mask_cpu);
            model_input.text_tokens_mask = std::move(shifted_mask_cpu);
        }
    }

    if (!shifted_features.empty()) {
        model_input.multimodal_features = std::move(shifted_features);
    } else {
        model_input.multimodal_features.reset();
    }

    if (!shifted_extra_input.empty()) {
        model_input.mm_extra_input = std::move(shifted_extra_input);
    } else {
        model_input.mm_extra_input.reset();
    }

    auto shifted_locs_cpu = torch::empty({static_cast<int64_t>(shifted_locs.size())}, pinned_i32);
    if (!shifted_locs.empty()) {
        std::memcpy(shifted_locs_cpu.data_ptr<int32_t>(), shifted_locs.data(), shifted_locs.size() * sizeof(int32_t));
    }
    host_holder.hold_host(shifted_locs_cpu);
    model_input.mm_features_locs =
        locs_was_cuda ? shifted_locs_cpu.to(locs_device, /*non_blocking=*/true) : std::move(shifted_locs_cpu);

    if (spans_was_defined) {
        const int64_t span_rows         = static_cast<int64_t>(shifted_locs.size());
        auto          shifted_spans_cpu = torch::empty({span_rows, 3}, pinned_i64);
        if (span_rows > 0) {
            std::memcpy(shifted_spans_cpu.data_ptr<int64_t>(),
                        shifted_spans.data(),
                        shifted_spans.size() * sizeof(int64_t));
        }
        host_holder.hold_host(shifted_spans_cpu);
        model_input.mm_features_spans =
            spans_was_cuda ? shifted_spans_cpu.to(spans_device, /*non_blocking=*/true) : std::move(shifted_spans_cpu);
    }
}

void MtpBatchStreamProcessor::updatePrefillPostDraftModelInput(const StreamGroups&    stream_groups,
                                                               GptModelInputs&        model_input,
                                                               const GptModelOutputs& model_output,
                                                               const SamplerOutput&   sampler_output,
                                                               TensorHolder&          host_holder) {
    model_input.is_draft_extend   = false;
    const auto   all_streams      = stream_groups.allStreams();
    const size_t batch_size       = sampler_output.token_ids.size(0);
    const size_t stream_row_count = std::accumulate(
        all_streams.begin(), all_streams.end(), size_t{0}, [](size_t count, const GenerateStreamPtr& stream) {
            return count + static_cast<size_t>(stream->nextBatchSize());
        });
    RTP_LLM_CHECK_WITH_INFO(stream_row_count == batch_size,
                            "prefill draft input stream rows %zu != sampler rows %zu",
                            stream_row_count,
                            batch_size);

    // The shared MTP helper shifts each row and appends its tail token. Intermediate
    // chunks use the next prompt token instead of the sampler's placeholder.
    const bool has_middle_chunk =
        std::any_of(all_streams.begin(), all_streams.end(), [](const auto& stream) { return stream->isMiddleChunk(); });
    auto tail_tokens = sampler_output.token_ids;
    if (has_middle_chunk) {
        tail_tokens = tail_tokens.narrow(1, tail_tokens.size(1) - 1, 1).clone();
    }
    const size_t  position_id_len_factor = model_input_gatherer_config_.position_id_len_factor;
    torch::Tensor next_position_ids;
    if (model_input.combo_position_ids.defined()) {
        next_position_ids = torch::empty({(int64_t)(batch_size * position_id_len_factor)}, torch::kInt32);
    }
    size_t row = 0;
    for (const auto& stream : all_streams) {
        const bool middle_chunk = stream->isMiddleChunk();
        for (int stream_row = 0; stream_row < stream->nextBatchSize(); ++stream_row, ++row) {
            if (middle_chunk) {
                tail_tokens.narrow(0, row, 1).fill_(stream->nextChunkBoundaryToken());
            }
            if (next_position_ids.defined()) {
                auto* positions = next_position_ids.data_ptr<int>() + row * position_id_len_factor;
                stream->generateNextPositionId(positions);
            }
        }
    }
    const bool skip_multimodal_shift =
        has_middle_chunk && model_input_gatherer_config_.is_multimodal && stream_groups.has_multimodal_input();
    if (skip_multimodal_shift) {
        const bool orig_features_cuda = model_input.multimodal_features.has_value()
                                        && !model_input.multimodal_features->empty()
                                        && model_input.multimodal_features->front().is_cuda();
        const bool prefer_cuda_features = orig_features_cuda
                                          || (model_output.all_hidden_states.defined()
                                              && model_output.all_hidden_states.is_cuda())
                                          || (model_input.combo_tokens.defined() && model_input.combo_tokens.is_cuda());
        rebuildShiftedMultimodalInputsForDraftPrefill(stream_groups, model_input, host_holder, prefer_cuda_features);
    }
    mtp::prepareDraftPrefillAfterTargetPrefill(model_input,
                                               model_output.all_hidden_states,
                                               tail_tokens,
                                               next_position_ids,
                                               position_id_len_factor,
                                               host_holder,
                                               skip_multimodal_shift);
    if (skip_multimodal_shift && model_input.combo_tokens_type_ids.defined()
        && model_input.combo_tokens_type_ids.numel() > 0 && model_input.text_tokens_mask.defined()
        && model_input.text_tokens_mask.numel() == model_input.combo_tokens_type_ids.numel()) {
        auto type_ids_cpu = (model_input.combo_tokens_type_ids.is_cpu() && model_input.combo_tokens_type_ids.is_contiguous()) ?
                                model_input.combo_tokens_type_ids.clone() :
                                model_input.combo_tokens_type_ids.cpu().contiguous();
        auto mask_cpu = (model_input.text_tokens_mask.is_cpu() && model_input.text_tokens_mask.is_contiguous()) ?
                            model_input.text_tokens_mask :
                            model_input.text_tokens_mask.cpu().contiguous();
        auto*       type_ptr = type_ids_cpu.data_ptr<int32_t>();
        const auto* mask_ptr = mask_cpu.data_ptr<int32_t>();
        int64_t     offset   = 0;
        for (const auto& stream : all_streams) {
            const int64_t chunk_len = stream->isContextStream() ?
                                          static_cast<int64_t>(stream->contextLength()) :
                                          static_cast<int64_t>(stream->currentExecuteTokens(0).size());
            const bool    middle    = stream->isContextStream() && stream->isMiddleChunk();
            for (int stream_row = 0; stream_row < stream->nextBatchSize(); ++stream_row) {
                if (middle && chunk_len > 0 && offset + chunk_len <= type_ids_cpu.numel()) {
                    const int64_t tail_idx = offset + chunk_len - 1;
                    if (mask_ptr[tail_idx] == 0) {
                        type_ptr[tail_idx] = 1;
                    }
                }
                offset += chunk_len;
            }
        }
        host_holder.hold_host(type_ids_cpu);
        model_input.combo_tokens_type_ids = model_input.combo_tokens_type_ids.is_cuda() ?
                                                type_ids_cpu.to(model_input.combo_tokens_type_ids.device(), true) :
                                                std::move(type_ids_cpu);
    }
}

void MtpBatchStreamProcessor::validatePrefillDSparkCommitInput(const GptModelInputs& model_input) const {
    // The commit call keeps the target's own incremental-prefill geometry:
    // combo = prompt suffix tokens, input_lengths = suffix rows,
    // prefix_lengths = reused prefix, feature rows handed off from the target's
    // normalized all_hidden_states into last_hidden_states (rank-local rows
    // under CP; the draft commit gathers only the projected KV). CacheStore
    // keys derive from these standard fields, which describe exactly the
    // committed prompt — no override channel needed.
    RTP_LLM_CHECK_WITH_INFO(propose_step_ > 0, "dspark draft width must be positive");
    RTP_LLM_CHECK_WITH_INFO(model_input.last_hidden_states.defined(),
                            "dspark prefill: target MTP hidden buffer did not provide aux features");
}

DSparkRoundState MtpBatchStreamProcessor::buildDSparkRoundState(const StreamGroups&   stream_groups,
                                                                const GptModelInputs& model_input,
                                                                TensorHolder&         host_holder) const {
    if (stream_groups.size() == 0) {
        return {};
    }
    DSparkRoundState result;
#if USING_CUDA
    RTP_LLM_CHECK_WITH_INFO(propose_step_ > 0 && dspark_mask_token_id_ >= 0,
                            "DSpARK requires positive draft width and non-negative mask token");
    if (!fusedDSparkRoundHead(stream_groups,
                              model_input,
                              host_holder,
                              dsparkQueryWidth(),
                              dspark_mask_token_id_,
                              result.anchors,
                              result.committed_ends,
                              result.proposal_tokens))
#endif
    {
        // A freshly handed-over PD stream carries its first generated token and
        // prompt length in the same fields, so new and old streams take one
        // identical path here.
        auto [anchors, committed_ends] = dsparkRoundHeadState(stream_groups, model_input, host_holder);
        result.anchors                 = std::move(anchors);
        result.committed_ends          = std::move(committed_ends);
    }
    result.position_bases = collectDSparkPositionBases(stream_groups, host_holder);
    result.engram_windows = model_input.engram_token_windows;
    return result;
}

void MtpBatchStreamProcessor::prepareDSparkProposeModelInput(const DSparkRoundState& round_state,
                                                             GptModelInputs&         model_input,
                                                             TensorHolder&           host_holder) {
    if (!round_state.anchors.defined() || round_state.anchors.numel() == 0) {
        return;
    }
    mtp::prepareDSparkProposeInput(model_input,
                                   round_state,
                                   propose_step_,
                                   dspark_mask_token_id_,
                                   dspark_sample_from_anchor_,
                                   dspark_propose_input_buffers_,
                                   host_holder);
}

void MtpBatchStreamProcessor::prepareDSparkTargetVerifyModelInput(const DSparkRoundState& round_state,
                                                                  GptModelInputs&         model_input,
                                                                  const torch::Tensor&    proposals,
                                                                  TensorHolder&           host_holder) {
    if (!round_state.anchors.defined() || round_state.anchors.numel() == 0) {
        return;
    }
    const int64_t batch_size = round_state.anchors.numel();

    RTP_LLM_CHECK_WITH_INFO(proposals.defined() && proposals.dim() == 2 && proposals.size(0) == batch_size
                                && proposals.size(1) == propose_step_,
                            "dspark verify: round-head proposals must be [%ld, %d]",
                            batch_size,
                            propose_step_);

    auto anchor_col = round_state.anchors.reshape({batch_size, 1});
    auto verify     = torch::cat({anchor_col, proposals.to(torch::kInt32)}, 1).reshape({-1});
    if (round_state.engram_windows.defined()) {
        model_input.engram_token_windows = mtp::makeEngramVerifyWindows(
            toCudaInt32(round_state.engram_windows, host_holder), verify.reshape({batch_size, propose_step_ + 1}));
    }
    model_input.prefix_lengths = round_state.committed_ends;
    setVerifyPairInputs(model_input, std::move(verify), batch_size, propose_step_ + 1, host_holder);
    model_input.combo_position_ids = mtp::expandDSparkPositionIds(round_state.position_bases, propose_step_ + 1);
    model_input.is_target_verify   = true;
}

void MtpBatchStreamProcessor::expandDSparkTargetVerifyPositionIdsFromProposal(GptModelInputs& model_input) const {
    if (!model_input.combo_position_ids.defined() || model_input.combo_position_ids.numel() == 0) {
        return;
    }
    const int64_t batch_size      = model_input.input_lengths.numel();
    const int64_t proposal_width  = dsparkQueryWidth();
    const int64_t position_factor = static_cast<int64_t>(model_input_gatherer_config_.position_id_len_factor);
    const int64_t expected        = batch_size * proposal_width * position_factor;
    RTP_LLM_CHECK_WITH_INFO(position_factor > 0 && model_input.combo_position_ids.numel() == expected,
                            "DSpARK proposal position shape mismatch: got %ld, expected %ld "
                            "(batch=%ld, width=%ld, factor=%ld)",
                            model_input.combo_position_ids.numel(),
                            expected,
                            batch_size,
                            proposal_width,
                            position_factor);
    auto bases = model_input.combo_position_ids.reshape({batch_size, proposal_width, position_factor}).select(1, 0);
    model_input.combo_position_ids = mtp::expandDSparkPositionIds(bases, propose_step_ + 1);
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

mtp::DraftInputLayout MtpBatchStreamProcessor::draftInputLayout() const {
    return mtp::selectDraftInputLayout(useMtpDeviceState());
}

void MtpBatchStreamProcessor::updateDecodePostDraftModelInput(
    GptModelInputs&                              model_input,
    const GptModelOutputs&                       model_output,
    const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
    const size_t                                 batch_size,
    torch::Tensor&                               hidden_states_d_t,
    TensorHolder&                                host_holder) {
    model_input.is_draft_extend = true;
    mtp::prepareDraftPrefillAfterVerify(model_input,
                                        model_output.all_hidden_states,
                                        speculative_sampler_output,
                                        batch_size,
                                        propose_step_,
                                        draftInputLayout(),
                                        model_input_gatherer_config_.position_id_len_factor,
                                        hidden_states_d_t,
                                        host_holder);
}

void MtpBatchStreamProcessor::updateOneStepDraftSamplerOutput(const StreamGroups& stream_groups,
                                                              SamplerOutput&      draft_sampler_output,
                                                              torch::Tensor&      draft_token_probs_d_t,
                                                              TensorHolder&       host_holder) {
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
        const auto& dev_probs     = stream->getDraftAllProbsGpu();
        const bool  use_dev_probs = useMtpDeviceState() && dev_probs.defined();
        RTP_LLM_CHECK_WITH_INFO(use_dev_probs || (sp_output_buffer && sp_output_buffer->all_probs.defined()),
                                "one-step MTP draft all_probs missing for stream %ld",
                                stream->streamId());
        draft_token_probs_list.push_back(use_dev_probs ? dev_probs : uploadHandoffInput(sp_output_buffer->all_probs));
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

    draft_token_probs_d_t          = torch::stack(draft_token_probs_list, 0).contiguous();
    draft_sampler_output.all_probs = draft_token_probs_d_t;
    draft_sampler_output.token_ids = std::move(draft_token_ids);
}

void MtpBatchStreamProcessor::updateMultiStepDraftSamplerOutput(const StreamGroups&         stream_groups,
                                                                SamplerOutput&              draft_sampler_output,
                                                                torch::Tensor&              draft_token_ids_d_t,
                                                                torch::Tensor&              spec_token_ids_d_t,
                                                                torch::Tensor&              draft_token_probs_d_t,
                                                                std::vector<torch::Tensor>& draft_token_probs_list) {
    std::vector<torch::Tensor> prev_draft_token_probs_list;
    for (const auto& stream : stream_groups.allStreams()) {
        auto sp_output_buffer = stream->getSPOutputBuffer();
        // Prefer device-state draft_all_probs (see comment in
        // updateOneStepDraftSamplerOutput for the same fallback contract).
        const auto& dev_probs = stream->getDraftAllProbsGpu();
        prev_draft_token_probs_list.push_back(
            useMtpDeviceState() && dev_probs.defined() ? dev_probs : uploadHandoffInput(sp_output_buffer->all_probs));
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
    RTP_LLM_LOG_DEBUG("propose_new_all_token_ids = [%s]", tensorDebugString(propose_new_all_token_ids).c_str());

    const size_t total_batch_size_out = stream_groups.totalSamplerBatchSizeOut();
    RTP_LLM_CHECK(total_batch_size_out == (size_t)new_all_token_ids.size(0));
    const size_t token_stride = new_all_token_ids.size(1);

    // Stream bookkeeping needs only the last sampled token from each row.
    const torch::Tensor new_last_token_ids = new_all_token_ids.select(1, token_stride - 1);
    // Keep CPU sampler input isolated: specUpdate may zero its token slice in perf tests.
    new_tokens_all.copy_(
        (new_last_token_ids.is_cuda() ? new_last_token_ids.contiguous().cpu() : new_last_token_ids).unsqueeze(1));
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
        if (propose_step_ > 1 && !is_block_draft_) {
            if (draft_last_hidden_states.defined() && draft_last_hidden_states.numel() > 0) {
                // CP: the draft forward output is rank-local, so the per-request
                // rows come from the draft model's MTP last-hidden buffer.
                last_hidden_states = cloneHiddenSlice(draft_last_hidden_states, batch_idx_out, 1);
            } else {
                last_hidden_states =
                    cloneHiddenSlice(draft_model_output.all_hidden_states, token_offset + token_size - 1, 1);
            }
        }

        const int64_t logprobs_offset =
            stream->generateConfig()->return_logprobs && !stream->hasLogprobsContentStarted() ? 1 : 0;
        const int64_t logprobs_count          = 1 - logprobs_offset;
        auto          content_tokens          = new_tokens.narrow(/*dim=*/1, logprobs_offset, logprobs_count);
        auto          compact_target_logprobs = gatherMtpTargetLogprobs(
            stream, target_logprobs, target_row_offset, next_batch_size, logprobs_count, content_tokens);

        StreamSpecUpdateInfo update_info{
            new_tokens, 1, torch::Tensor(), std::move(last_hidden_states), std::move(propose_all_probs)};
        update_info.token_logprobs        = std::move(compact_target_logprobs.token_logprobs);
        update_info.top_logprob_token_ids = std::move(compact_target_logprobs.top_logprob_token_ids);
        update_info.top_logprobs          = std::move(compact_target_logprobs.top_logprobs);
        update_info.logprobs_offset       = static_cast<int32_t>(logprobs_offset);
        update_info.kv_ready_token_count = stream->seqLength();
        spec_update_infos.push_back(std::move(update_info));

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

void MtpBatchStreamProcessor::prepareDecodeSpecUpdateInfo(
    const StreamGroups&                          stream_groups,
    const speculative::SpeculativeSamplerOutput& spec_decode_output,
    const MergedOutput&                          draft_prefill_output,
    MtpTargetLogprobs&                           target_logprobs,
    std::vector<StreamSpecUpdateInfo>&           spec_update_infos,
    const MtpDecodeDispatchSnapshot*             snapshot) const {
    finalizeDecodeTargetLogprobs(stream_groups, spec_decode_output, target_logprobs);
    const auto     accepted         = mtp::getHostAcceptedTokens(spec_decode_output);
    const auto&    accept_len       = accepted.lengths;
    const auto&    accept_tokens    = accepted.token_ids;
    const auto&    verified_lengths = spec_decode_output.verified_draft_lengths_cpu;
    const int32_t* verified         = verified_lengths.defined() && !verified_lengths.is_cuda()
                                      && verified_lengths.scalar_type() == torch::kInt32 && verified_lengths.dim() == 1
                                      && verified_lengths.is_contiguous()
                                      && verified_lengths.numel() >= static_cast<int64_t>(stream_groups.size()) ?
                                          verified_lengths.data_ptr<int32_t>() :
                                          nullptr;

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
        torch::Tensor propose_all_probs;
        if (snapshot && snapshot->all_probs.defined()) {
            propose_all_probs = snapshot->all_probs.narrow(0, batch_idx_out, next_batch_size);
        } else if (draft_sampler_output.all_probs.defined()) {
            propose_all_probs =
                draft_sampler_output.all_probs.narrow(0, batch_idx_out, next_batch_size).to(torch::kCUDA).clone();
        }

        // This scalar read runs on the bookkeeping worker after accept_len is
        // ready, so it does not sync the main thread. Move to main thread only
        // after replacing .item() with a device-side index.
        int cur_accept_len = accept_len[batch_idx_out].item<int>();

        torch::Tensor last_hidden_states;
        if (propose_step_ > 1 && !is_block_draft_) {
            last_hidden_states =
                snapshot ? snapshot->last_hidden.narrow(0, batch_idx_out, 1) :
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
        StreamSpecUpdateInfo spec_update_info{accept_tokens_tensor,
                                              cur_accept_len,
                                              torch::Tensor(),
                                              std::move(last_hidden_states),
                                              std::move(propose_all_probs)};
        spec_update_info.speculative_propose_step = propose_step_;
        spec_update_info.accepted_draft_tokens    = std::max(0, cur_accept_len - 1);
        spec_update_info.verified_draft_tokens    = verified && batch_idx_out < verified_lengths.numel() ?
                                                        verified[batch_idx_out] :
                                                        spec_decode_output.verified_draft_length;
        // Per-stream verify errors from SpecLogitsVerifyRunner ride the update
        // path so grammar/think mask failures reach the stream (main #1006).
        const size_t stream_idx = spec_update_infos.size();
        if (stream_idx < spec_decode_output.processor_errors.size()) {
            spec_update_info.error_info = spec_decode_output.processor_errors[stream_idx];
        }
        spec_update_info.token_logprobs        = std::move(compact_target_logprobs.token_logprobs);
        spec_update_info.top_logprob_token_ids = std::move(compact_target_logprobs.top_logprob_token_ids);
        spec_update_info.top_logprobs          = std::move(compact_target_logprobs.top_logprobs);
        spec_update_info.logprobs_offset       = static_cast<int32_t>(logprobs_offset);
        spec_update_info.kv_ready_token_count = stream->seqLength() + cur_accept_len - 1;
        spec_update_infos.push_back(std::move(spec_update_info));

        // Draft hidden layout differs per mode: the device-state path keeps a
        // dense (propose_step_+1) rows/stream layout, while the default sync
        // path compacts draft inputs (and thus hidden rows) to accept_len.
        token_offset += draftInputLayout() == mtp::DraftInputLayout::FIXED_WIDTH ? (propose_step_ + 1) : cur_accept_len;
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
    const auto& all_streams = stream_groups.allStreams();
    if (all_streams.empty()) {
        model_input.last_hidden_states = torch::Tensor();
        return;
    }
    c10::ScalarType dtype       = c10::ScalarType::Undefined;
    size_t          hidden_size = 0;

    // Prefer main-thread device-state hidden_states to avoid racing worker
    // writes to sp_output_buffer when DROP_BROAD_SYNC=1. Fallback covers older
    // or first-step streams without published device state.
    auto pick_hidden_states = [](const GenerateStreamPtr& stream) -> torch::Tensor {
        auto dev = stream->getLastHiddenStatesGpu();
        if (dev.defined()) {
            return dev;
        }
        return uploadHandoffInput(stream->getSPOutputBuffer()->hidden_states);
    };

    std::vector<torch::Tensor> hidden_sources;
    hidden_sources.reserve(all_streams.size());
    size_t all_hidden_tokens_num = 0;
    for (const auto& stream : all_streams) {
        auto hidden_states = pick_hidden_states(stream);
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
        hidden_sources.push_back(std::move(hidden_states));
    }

    // copy hidden
    torch::Tensor all_hidden_states;
    if (hidden_sources.size() == 1) {
        all_hidden_states = std::move(hidden_sources.front());
    } else {
        RTP_LLM_PROFILE_SCOPE("normal_engine.mtp_batch_stream_processor.gather_hidden_states.fused_copy");
        all_hidden_states = torch::empty({(int64_t)all_hidden_tokens_num, (int64_t)hidden_size},
                                         torch::TensorOptions().dtype(dtype).device(torch::kCUDA));

        bool all_sources_fused_copy_ready = true;
        for (const auto& hidden_states : hidden_sources) {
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
            for (const auto& hidden_states : hidden_sources) {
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
            for (const auto& hidden_states : hidden_sources) {
                auto        hidden_num    = hidden_states.size(0);
                all_hidden_states.narrow(0, index, hidden_num).copy_(hidden_states);
                index += hidden_num;
            }
        }
    }

    model_input.last_hidden_states = all_hidden_states;
}

void MtpBatchStreamProcessor::finalizeDecodeTargetLogprobs(
    const StreamGroups&                          stream_groups,
    const speculative::SpeculativeSamplerOutput& spec_decode_output,
    MtpTargetLogprobs&                           target_logprobs) const {
    if (!target_logprobs.defined() || target_logprobs.finalized()) {
        return;
    }

    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    const auto accepted  = mtp::getHostAcceptedTokens(spec_decode_output);
    auto       selection = collectAcceptedMtpLogprobRows(stream_groups,
                                                   accepted.lengths,
                                                   accepted.token_ids,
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
                                        accepted.token_ids;
    finalizeSelectedMtpTargetLogprobs(target_logprobs, emitted_token_ids, selection.rows);
}

}  // namespace rtp_llm
