#include "rtp_llm/cpp/normal_engine/speculative/MtpCompute.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpTargetLogprobs.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorStates.h"
#include "rtp_llm/cpp/utils/TensorDebugUtils.h"
#include "rtp_llm/cpp/utils/StringUtil.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#endif
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <map>
#include <numeric>
#include <string>
#include <vector>
#include <cstring>

namespace rtp_llm {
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
    auto chronological = torch::cat({anchor.flip({1}), tokens}, 1);
    auto indexes       = lengths.reshape({-1, 1}).to(torch::kLong)
                   + torch::arange(3, -1, -1, lengths.options().dtype(torch::kLong)).reshape({1, 4});
    return chronological.gather(1, indexes);
}

void MtpBatchStreamProcessor::advanceLinearCacheBlockTableInPlace(torch::Tensor&                   next_table,
                                                                  const torch::Tensor&             previous_seq_lengths,
                                                                  const torch::Tensor&             accept_lengths,
                                                                  const std::vector<CacheGroupType>& group_types,
                                                                  int64_t seq_size_per_block) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.advance_linear_cache_block_table");
    RTP_LLM_CHECK_WITH_INFO(next_table.defined() && next_table.is_cuda()
                                && next_table.scalar_type() == torch::kInt32 && next_table.dim() == 3,
                            "MTP cache snapshot source must be CUDA int32 [group,batch,blocks]");
    RTP_LLM_CHECK_WITH_INFO(previous_seq_lengths.defined() && previous_seq_lengths.is_cuda()
                                && previous_seq_lengths.scalar_type() == torch::kInt32
                                && previous_seq_lengths.dim() == 1,
                            "MTP cache snapshot previous_seq_lengths must be CUDA int32 [batch]");
    RTP_LLM_CHECK_WITH_INFO(accept_lengths.defined() && accept_lengths.is_cuda()
                                && accept_lengths.scalar_type() == torch::kInt32 && accept_lengths.dim() == 1,
                            "MTP cache snapshot accept_lengths must be CUDA int32 [batch]");
    RTP_LLM_CHECK_WITH_INFO(seq_size_per_block > 0, "MTP cache snapshot block size must be positive");

    const int64_t group_count = next_table.size(0);
    const int64_t batch_size  = next_table.size(1);
    const int64_t block_count = next_table.size(2);
    RTP_LLM_CHECK_WITH_INFO(static_cast<int64_t>(group_types.size()) == group_count,
                            "MTP cache snapshot group count mismatch: table=%ld config=%zu",
                            group_count,
                            group_types.size());
    RTP_LLM_CHECK_WITH_INFO(previous_seq_lengths.numel() == batch_size && accept_lengths.numel() == batch_size,
                            "MTP cache snapshot batch mismatch: table=%ld previous=%ld accept=%ld",
                            batch_size,
                            previous_seq_lengths.numel(),
                            accept_lengths.numel());
    if (batch_size == 0 || block_count == 0) {
        return;
    }

#if USING_CUDA
    if (group_count <= 64) {
        uint64_t linear_group_mask = 0;
        for (int64_t group_id = 0; group_id < group_count; ++group_id) {
            if (group_types[static_cast<size_t>(group_id)] == CacheGroupType::LINEAR) {
                linear_group_mask |= (uint64_t{1} << group_id);
            }
        }
        if (!next_table.is_contiguous()) {
            next_table = next_table.contiguous();
        }
        if (linear_group_mask != 0) {
            invokeMtpAdvanceLinearCacheBlockTable(next_table,
                                                  previous_seq_lengths.contiguous(),
                                                  accept_lengths.contiguous(),
                                                  linear_group_mask,
                                                  seq_size_per_block,
                                                  cuda_graph::graphGetCurrentStream().stream());
        }
        return;
    }
#endif
    next_table =
        advanceLinearCacheBlockTable(next_table, previous_seq_lengths, accept_lengths, group_types, seq_size_per_block);
}

void MtpBatchStreamProcessor::advanceLinearCacheBlockTableInPlace(torch::Tensor&                   next_table,
                                                                  const torch::Tensor&             previous_seq_lengths,
                                                                  const torch::Tensor&             accept_lengths,
                                                                  const std::vector<CacheGroupType>& group_types,
                                                                  const std::vector<int64_t>&        group_spans) {
#if USING_CUDA
    const int64_t group_count = next_table.defined() && next_table.dim() == 3 ? next_table.size(0) : -1;
    if (group_count > 0 && group_count <= 64 && static_cast<int64_t>(group_spans.size()) == group_count
        && static_cast<int64_t>(group_types.size()) == group_count) {
        int64_t common_span      = -1;
        bool    has_uniform_span = true;
        bool    has_linear       = false;
        for (int64_t group_id = 0; group_id < group_count; ++group_id) {
            if (group_types[static_cast<size_t>(group_id)] == CacheGroupType::LINEAR) {
                has_linear         = true;
                const int64_t span = group_spans[static_cast<size_t>(group_id)];
                if (span <= 0) {
                    has_uniform_span = false;
                    break;
                }
                if (common_span < 0) {
                    common_span = span;
                } else if (span != common_span) {
                    has_uniform_span = false;
                    break;
                }
            }
        }
        if (!has_linear) {
            common_span = 1;
        }
        if (has_uniform_span && common_span > 0) {
            advanceLinearCacheBlockTableInPlace(
                next_table, previous_seq_lengths, accept_lengths, group_types, common_span);
            return;
        }
    }
#endif
    next_table =
        advanceLinearCacheBlockTable(next_table, previous_seq_lengths, accept_lengths, group_types, group_spans);
}

torch::Tensor MtpBatchStreamProcessor::advanceLinearCacheBlockTable(const torch::Tensor& current_table,
                                                                    const torch::Tensor& previous_seq_lengths,
                                                                    const torch::Tensor& accept_lengths,
                                                                    const std::vector<CacheGroupType>& group_types,
                                                                    int64_t seq_size_per_block) {
    return advanceLinearCacheBlockTable(current_table,
                                        previous_seq_lengths,
                                        accept_lengths,
                                        group_types,
                                        std::vector<int64_t>(group_types.size(), seq_size_per_block));
}

torch::Tensor MtpBatchStreamProcessor::advanceLinearCacheBlockTable(const torch::Tensor& current_table,
                                                                    const torch::Tensor& previous_seq_lengths,
                                                                    const torch::Tensor& accept_lengths,
                                                                    const std::vector<CacheGroupType>& group_types,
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
    RTP_LLM_CHECK_WITH_INFO(static_cast<int64_t>(group_types.size()) == group_count,
                            "MTP cache snapshot group count mismatch: table=%ld config=%zu",
                            group_count,
                            group_types.size());
    RTP_LLM_CHECK_WITH_INFO(static_cast<int64_t>(group_spans.size()) == group_count,
                            "MTP cache snapshot span count mismatch: table=%ld spans=%zu",
                            group_count,
                            group_spans.size());
    for (int64_t group_id = 0; group_id < group_count; ++group_id) {
        if (group_types[static_cast<size_t>(group_id)] == CacheGroupType::LINEAR) {
            RTP_LLM_CHECK_WITH_INFO(group_spans[static_cast<size_t>(group_id)] > 0,
                                    "MTP LINEAR cache snapshot span must be positive: group=%ld span=%ld",
                                    group_id,
                                    group_spans[static_cast<size_t>(group_id)]);
        }
    }
    RTP_LLM_CHECK_WITH_INFO(previous_seq_lengths.numel() == batch_size && accept_lengths.numel() == batch_size,
                            "MTP cache snapshot batch mismatch: table=%ld previous=%ld accept=%ld",
                            batch_size,
                            previous_seq_lengths.numel(),
                            accept_lengths.numel());
    if (batch_size == 0 || block_count == 0
        || std::find(group_types.begin(), group_types.end(), CacheGroupType::LINEAR) == group_types.end()) {
        return current_table.clone();
    }
#if USING_CUDA
    if (group_count <= 64) {
        int64_t common_span      = -1;
        bool    has_uniform_span = true;
        for (int64_t group_id = 0; group_id < group_count; ++group_id) {
            if (group_types[static_cast<size_t>(group_id)] == CacheGroupType::LINEAR) {
                const int64_t span = group_spans[static_cast<size_t>(group_id)];
                if (common_span < 0) {
                    common_span = span;
                } else if (span != common_span) {
                    has_uniform_span = false;
                    break;
                }
            }
        }
        if (has_uniform_span && common_span > 0) {
            auto next_table = current_table.contiguous().clone();
            advanceLinearCacheBlockTableInPlace(
                next_table, previous_seq_lengths, accept_lengths, group_types, common_span);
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

    auto next_table = current_table.clone();
    for (int64_t group_id = 0; group_id < group_count; ++group_id) {
        if (group_types[static_cast<size_t>(group_id)] != CacheGroupType::LINEAR) {
            continue;
        }
        const auto seq_size_per_block = group_spans[static_cast<size_t>(group_id)];
        auto       permutation        = identity.clone();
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

        next_table.select(0, group_id).copy_(current_table.select(0, group_id).gather(1, permutation));
    }
    return next_table;
}

#if USING_CUDA
namespace {

bool collectStreamPositionOffsets(const std::list<GenerateStreamPtr>& streams,
                                  size_t                              factor,
                                  std::vector<int32_t>&               offsets) {
    offsets.clear();
    if (factor == 0 || streams.empty()) {
        return false;
    }
    const size_t batch_size = streams.size();
    offsets.resize(batch_size * factor, 0);
    bool             any_nonzero = false;
    int              stack_buf[16];
    std::vector<int> heap_buf;
    int*             buf = (factor <= 16) ? stack_buf : (heap_buf.resize(factor), heap_buf.data());
    size_t           b   = 0;
    for (const auto& stream : streams) {
        const int32_t anchor = stream->generateNextPositionId(buf, stream->inputLength());
        for (size_t d = 0; d < factor; ++d) {
            const int32_t diff = buf[d] - anchor;
            if (diff != 0) {
                any_nonzero = true;
            }
            offsets[b * factor + d] = diff;
        }
        ++b;
    }
    return any_nonzero;
}

const void* extractLastColumnScalarPtr(const torch::Tensor&        tensor,
                                       std::vector<torch::Tensor>& keep_alive,
                                       uint8_t&                    is_i64) {
    RTP_LLM_CHECK_WITH_INFO(tensor.defined() && tensor.numel() >= 1,
                            "expected non-empty tensor for device draft token/len");
    RTP_LLM_CHECK_WITH_INFO(tensor.scalar_type() == torch::kInt32 || tensor.scalar_type() == torch::kInt64,
                            "expected int32/int64 tensor for device draft token/len, got %s",
                            c10::toString(tensor.scalar_type()));
    is_i64 = (tensor.scalar_type() == torch::kInt64) ? 1 : 0;
    if (tensor.dim() == 0) {
        return is_i64 ? static_cast<const void*>(tensor.data_ptr<int64_t>()) :
                        static_cast<const void*>(tensor.data_ptr<int32_t>());
    }
    if (tensor.dim() >= 1 && tensor.is_contiguous() && tensor.numel() == tensor.size(-1)) {
        const int64_t offset = tensor.numel() - 1;
        return is_i64 ? static_cast<const void*>(tensor.data_ptr<int64_t>() + offset) :
                        static_cast<const void*>(tensor.data_ptr<int32_t>() + offset);
    }
    const int64_t last_col = tensor.size(-1) - 1;
    auto          flat     = tensor.select(-1, last_col).reshape({-1}).contiguous();
    RTP_LLM_CHECK_WITH_INFO(flat.numel() == 1, "expected 1 element per stream in last column, got %ld", flat.numel());
    keep_alive.push_back(flat);
    return is_i64 ? static_cast<const void*>(flat.data_ptr<int64_t>()) :
                    static_cast<const void*>(flat.data_ptr<int32_t>());
}

}  // namespace
#endif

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

#if USING_CUDA
    if (authoritative_prefix_lengths.defined()) {
        RTP_LLM_CHECK_WITH_INFO(stream_groups.size() == batch_size,
                                "MTP target verify position batch mismatch: streams=%zu position_rows=%zu",
                                stream_groups.size(),
                                batch_size);
        std::vector<int32_t> pos_offsets;
        const bool           any_nonzero =
            collectStreamPositionOffsets(stream_groups.allStreams(), position_id_len_factor, pos_offsets);
        model_input.combo_position_ids = torch::empty(
            {static_cast<int64_t>(batch_size * target_width * position_id_len_factor)},
            torch::TensorOptions().dtype(torch::kInt32).device(authoritative_prefix_lengths.device()));
        mtp_device_kernels::invokeMtpExpandPositionIdsFromPrefix(authoritative_prefix_lengths,
                                                                 any_nonzero ? &pos_offsets : nullptr,
                                                                 static_cast<int>(target_width),
                                                                 static_cast<int>(position_id_len_factor),
                                                                 model_input.combo_position_ids,
                                                                 &pinned_scratch_);
        return;
    }
#endif

    // Device-authoritative callers expand verify steps on CUDA; only their
    // stream-derived base row needs pinned host storage and upload.
    const size_t host_steps = authoritative_prefix_lengths.defined() ? 1 : target_width;
    auto         target_combo_position_ids =
        torch::empty({static_cast<int64_t>(batch_size * host_steps * position_id_len_factor)}, torch::kInt32)
            .pin_memory();

    int* dst_position_ids = target_combo_position_ids.data_ptr<int>();
    if (stream_groups.empty()) {
        // Non-driver TP ranks only need a correctly shaped placeholder here; draftModelDecode broadcasts rank0's
        // stream-derived combo_position_ids into this storage before target verify.
        target_combo_position_ids.zero_();
        model_input.combo_position_ids = std::move(target_combo_position_ids);
        return;
    }

    RTP_LLM_CHECK_WITH_INFO(stream_groups.size() == batch_size,
                            "MTP target verify position batch mismatch: streams=%zu position_rows=%zu",
                            stream_groups.size(),
                            batch_size);

    size_t batch_idx = 0;
    auto   host_position_anchors =
        authoritative_prefix_lengths.defined() ?
              torch::empty({static_cast<int64_t>(batch_size)}, torch::TensorOptions(torch::kInt32).pinned_memory(true)) :
              torch::Tensor();
    // Speculative decoding rejects num_return_sequences > 1 and beam search before this path.
    for (const auto& stream : stream_groups.allStreams()) {
        int* base_position_ids = dst_position_ids + batch_idx * host_steps * position_id_len_factor;
        // The device-authoritative path must not read seqLength(): async host
        // bookkeeping can mutate it concurrently. inputLength() is immutable
        // and only acts as a reference anchor before device-side rebasing.
        const int32_t host_position_anchor =
            authoritative_prefix_lengths.defined() ?
                stream->generateNextPositionId(base_position_ids, stream->inputLength()) :
                stream->generateNextPositionId(base_position_ids);
        // Multimodal styles may carry a constant per-axis offset from the
        // canonical reference anchor returned above.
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
    model_input.prefix_lengths_host.reset();
    model_input.input_lengths_host.reset();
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
    stream_groups.updateStreams(spec_update_infos, prefill_output.recorded_batch);

    RTP_LLM_LOG_DEBUG("dispatch prefill done");
    return absl::OkStatus();
}

absl::Status MtpBatchStreamProcessor::dispatchDecode(const StreamGroups&                          stream_groups,
                                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                                     const MergedOutput& draft_prefill_output) const {
    return dispatchDecode(stream_groups, spec_decode_output, draft_prefill_output, MtpTargetLogprobs{}, 0, false);
}

absl::Status MtpBatchStreamProcessor::dispatchDecode(const StreamGroups&                          stream_groups,
                                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                                     const MergedOutput&                          draft_prefill_output,
                                                     size_t effective_propose_step,
                                                     bool   fixed_width_hidden_rows) const {
    return dispatchDecode(stream_groups,
                          spec_decode_output,
                          draft_prefill_output,
                          MtpTargetLogprobs{},
                          effective_propose_step,
                          fixed_width_hidden_rows);
}

absl::Status MtpBatchStreamProcessor::dispatchDecode(const StreamGroups&                          stream_groups,
                                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                                     const MergedOutput&                          draft_prefill_output,
                                                     MtpTargetLogprobs                            target_logprobs,
                                                     size_t effective_propose_step,
                                                     bool   fixed_width_hidden_rows) const {
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);

    std::vector<StreamSpecUpdateInfo> spec_update_infos;

    prepareDecodeSpecUpdateInfo(stream_groups,
                                spec_decode_output,
                                draft_prefill_output,
                                target_logprobs,
                                spec_update_infos,
                                effective_propose_step,
                                fixed_width_hidden_rows);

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
    auto model_input = NormalBatchStreamProcessor::gatherModelInput(stream_groups, host_holder);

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
        model_input.value().engram_token_windows = torch::cat(history, 0);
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
        auto round                                     = std::move(round_status.value());
        host.slot_ids.data_ptr<int32_t>()[row]         = round.lease->slot_id;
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
#if USING_CUDA
    std::vector<mtp_device_kernels::CacheSnapshotOverlayDesc> overlay_rows;
    std::vector<torch::Tensor>                                 keep_alive_tables;
    int64_t                                                    row         = 0;
    int64_t                                                    max_src_w   = 0;
    int64_t                                                    max_src_kw  = 0;
    int64_t                                                    snap_phys_g = -1;
    int64_t                                                    snap_kern_g = -1;
    std::optional<at::Device>                                  snap_device;

    for (const auto& stream : stream_groups.decodeStreams()) {
        const auto state        = stream->getMtpAsyncDeviceState();
        const bool use_snapshot = GenerateStream::hasMtpCacheSnapshot(state);
        if (use_snapshot) {
            RTP_LLM_CHECK_WITH_INFO(stream->maxBatchSize() == 1 && !stream->hasNumBeams(),
                                    "MTP cache snapshots require one non-beam sequence per stream, stream=%ld",
                                    stream->streamId());
            auto physical = state.next_kv_cache_block_id_gpu;
            auto kernel   = state.next_kv_cache_kernel_block_id_gpu;
            RTP_LLM_CHECK_WITH_INFO(physical.defined() && physical.is_cuda() && physical.scalar_type() == torch::kInt32
                                        && physical.dim() == 3 && physical.size(1) == 1 && kernel.defined()
                                        && kernel.is_cuda() && kernel.scalar_type() == torch::kInt32
                                        && kernel.dim() == 3 && kernel.size(1) == 1,
                                    "MTP cache snapshots require CUDA int32 [group,1,blocks] physical/kernel tensors");
            if (physical.stride(2) != 1 || (physical.size(0) > 1 && physical.stride(0) <= 0)) {
                physical = physical.contiguous();
            }
            if (kernel.stride(2) != 1 || (kernel.size(0) > 1 && kernel.stride(0) <= 0)) {
                kernel = kernel.contiguous();
            }
            host_holder.hold(physical);
            host_holder.hold(kernel);
            keep_alive_tables.push_back(physical);
            keep_alive_tables.push_back(kernel);
            if (!snap_device.has_value()) {
                snap_device = physical.device();
                snap_phys_g = physical.size(0);
                snap_kern_g = kernel.size(0);
            } else {
                RTP_LLM_CHECK_WITH_INFO(physical.size(0) == snap_phys_g && kernel.size(0) == snap_kern_g,
                                        "MTP cache snapshot group mismatch across streams");
            }
            max_src_w  = std::max(max_src_w, physical.size(2));
            max_src_kw = std::max(max_src_kw, kernel.size(2));

            mtp_device_kernels::CacheSnapshotOverlayDesc desc{};
            desc.src_blocks              = physical.data_ptr<int32_t>();
            desc.src_kernel_blocks       = kernel.data_ptr<int32_t>();
            desc.row_b                   = static_cast<int32_t>(row);
            desc.src_w                   = static_cast<int32_t>(physical.size(2));
            desc.src_kw                  = static_cast<int32_t>(kernel.size(2));
            desc.src_group_stride        = static_cast<int32_t>(physical.stride(0));
            desc.src_kernel_group_stride = static_cast<int32_t>(kernel.stride(0));
            overlay_rows.push_back(desc);
        }
        row += use_snapshot ? 1 : stream->currentBatchSize();
    }

    if (overlay_rows.empty()) {
        return;
    }

    const int64_t total_rows   = row;
    const bool    all_steady   = (static_cast<int64_t>(overlay_rows.size()) == total_rows);
    const auto&   phys_in      = model_input.kv_cache_block_id;
    const auto&   kern_in      = model_input.kv_cache_kernel_block_id;
    RTP_LLM_CHECK_WITH_INFO(phys_in.defined() && phys_in.dim() == 3 && kern_in.defined() && kern_in.dim() == 3,
                            "MTP cache snapshot overlay requires physical and kernel [group,batch,blocks] inputs");
    RTP_LLM_CHECK_WITH_INFO(snap_phys_g == phys_in.size(0) && snap_kern_g == kern_in.size(0),
                            "MTP cache snapshot group mismatch: source=(%ld,%ld) destination=(%ld,%ld)",
                            snap_phys_g,
                            snap_kern_g,
                            phys_in.size(0),
                            kern_in.size(0));
    RTP_LLM_CHECK_WITH_INFO(max_src_w <= phys_in.size(2),
                            "MTP cache snapshot exceeds destination width: source=%ld destination=%ld",
                            max_src_w,
                            phys_in.size(2));
    RTP_LLM_CHECK_WITH_INFO(max_src_kw <= kern_in.size(2),
                            "MTP cache snapshot exceeds destination width: source=%ld destination=%ld",
                            max_src_kw,
                            kern_in.size(2));

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(*snap_device);
    if (all_steady) {
        // Every decode row already has a device snapshot: allocate fresh CUDA
        // destinations and skip uploading stale pinned CPU block tables.
        model_input.kv_cache_block_id =
            torch::empty({phys_in.size(0), phys_in.size(1), phys_in.size(2)}, cuda_i32);
        model_input.kv_cache_kernel_block_id =
            torch::empty({kern_in.size(0), kern_in.size(1), kern_in.size(2)}, cuda_i32);
    } else {
        model_input.kv_cache_block_id        = toCudaInt32(model_input.kv_cache_block_id, host_holder);
        model_input.kv_cache_kernel_block_id = toCudaInt32(model_input.kv_cache_kernel_block_id, host_holder);
        if (!model_input.kv_cache_block_id.is_contiguous()) {
            model_input.kv_cache_block_id = model_input.kv_cache_block_id.contiguous();
        }
        if (!model_input.kv_cache_kernel_block_id.is_contiguous()) {
            model_input.kv_cache_kernel_block_id = model_input.kv_cache_kernel_block_id.contiguous();
        }
    }
    RTP_LLM_CHECK_WITH_INFO(
        model_input.kv_cache_block_id.defined() && model_input.kv_cache_block_id.is_cuda()
            && model_input.kv_cache_block_id.scalar_type() == torch::kInt32 && model_input.kv_cache_block_id.dim() == 3
            && model_input.kv_cache_kernel_block_id.defined() && model_input.kv_cache_kernel_block_id.is_cuda()
            && model_input.kv_cache_kernel_block_id.scalar_type() == torch::kInt32
            && model_input.kv_cache_kernel_block_id.dim() == 3,
        "MTP cache snapshot overlay requires physical and kernel CUDA int32 destinations "
        "[group,batch,blocks]");

    mtp_device_kernels::invokeMtpOverlayCacheSnapshots(
        overlay_rows, model_input.kv_cache_block_id, &model_input.kv_cache_kernel_block_id, &pinned_scratch_);
#else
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
            host_holder.hold(physical);
            host_holder.hold(kernel);
            bucket.physical_tables.push_back(physical);
            bucket.kernel_tables.push_back(kernel);
            bucket.rows.push_back(row);
        }
        row += use_snapshot ? 1 : stream->currentBatchSize();
    }

    if (buckets.empty()) {
        return;
    }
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
#endif
}

absl::StatusOr<SamplerInputs>
MtpBatchStreamProcessor::gatherSpecSamplerInput(const StreamGroups&                         stream_groups,
                                                const GptModelOutputs&                      model_output,
                                                const SpecLogitsVerifyRunner::LaunchResult& spec_logits_result,
                                                const torch::Tensor&                        draft_token_ids,
                                                bool   allow_compact_token_ids,
                                                size_t effective_propose_step) const {
    RTP_LLM_PROFILE_SCOPE("mtp_batch_stream_processor.gather_spec_sampler_input");
    RTP_LLM_CHECK(!stream_groups.empty());
    const size_t       active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
    auto               all_streams         = stream_groups.allStreams();
    ReturnAllProbsMode return_all_probs    = stream_groups.needReturnAllProbs();

    bool can_compact_tokens   = allow_compact_token_ids && model_output.logits.is_cuda();
    bool need_preserve_logits = false;
    for (auto& stream : all_streams) {
        RTP_LLM_CHECK_WITH_INFO(stream->maxBatchSize() == 1, "stream tile num must be 1 in ScoreExecutor");
        need_preserve_logits |= (stream->returnLogits() || stream->calculateSoftmaxProbs());
        if (can_compact_tokens) {
            const auto& cfg = stream->generateConfig();
            if (cfg->repetition_penalty != 1.0f || cfg->presence_penalty != 0.0f
                || cfg->frequency_penalty != 0.0f || cfg->no_repeat_ngram_size.value_or(0) > 0
                || stream->currentNumBeams() > 1 || stream->nextNumBeams() > 1) {
                can_compact_tokens = false;
            }
        }
    }

    size_t score_len        = active_propose_step + 1;
    size_t total_batch_size = stream_groups.size() * score_len;

    SamplerInputs sampler_inputs = allocateSamplerInputs(
        stream_groups, total_batch_size, total_batch_size, active_propose_step, /*skip_token_ids_alloc=*/can_compact_tokens);
    fillSamplerCommonInputs(sampler_inputs, all_streams, true, active_propose_step);

    int64_t batch_idx = 0;
    for (auto& stream : all_streams) {
        auto seq_len = static_cast<int64_t>(stream->seqLength());
        if (!can_compact_tokens) {
            auto complete_token_ids = stream->completeTokenIds();
            copyScoreSamplerTokenIds(
                sampler_inputs.token_ids, complete_token_ids, batch_idx, static_cast<int64_t>(score_len), seq_len);
        }
        RTP_LLM_CHECK_WITH_INFO(
            seq_len + static_cast<int64_t>(active_propose_step) <= static_cast<int64_t>(sampler_inputs.step + 1),
            "MTP verify sampler history exceeds its allocated width: seq_len=%ld gamma=%zu step=%zu",
            seq_len,
            active_propose_step,
            sampler_inputs.step);
        batch_idx += static_cast<int64_t>(score_len);
        if (!can_compact_tokens) {
            RTP_LLM_LOG_DEBUG("stream [%s], sampler inputs token ids = [%s]",
                              stream->streamLogTag().c_str(),
                              tensorDebugStringWithData<int32_t>(sampler_inputs.token_ids).c_str());
        }
    }

    RTP_LLM_CHECK_WITH_INFO(model_output.logits.dim() == 2
                                && model_output.logits.size(1) >= static_cast<int64_t>(vocab_size_),
                            "MTP target logits width %ld is smaller than vocab size %zu",
                            model_output.logits.dim() == 2 ? model_output.logits.size(1) : -1,
                            vocab_size_);
    sampler_inputs.vocab_size = vocab_size_;
    if (return_all_probs != ReturnAllProbsMode::NONE) {
        sampler_inputs.all_probs = torch::zeros({(int64_t)total_batch_size, (int64_t)vocab_size_},
                                                torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        if (return_all_probs == ReturnAllProbsMode::ORIGINAL) {
            sampler_inputs.return_original_all_probs = true;
        }
    }

    const auto batch_size = static_cast<int64_t>(stream_groups.size());
    const auto gamma      = static_cast<int64_t>(active_propose_step);
    const auto rows       = static_cast<int64_t>(score_len);
    RTP_LLM_CHECK_WITH_INFO(draft_token_ids.defined() && draft_token_ids.scalar_type() == torch::kInt32
                                && draft_token_ids.dim() == 2 && draft_token_ids.size(0) == batch_size
                                && draft_token_ids.size(1) == gamma,
                            "MTP verify draft tokens must be int32 [B,gamma]");

    if (can_compact_tokens) {
        // Width 2 satisfies canUseCompactSamplerOutput (size(1) > 1); sampleGreedy
        // writes sampled token IDs to column size(1)-1 and rejection_sampling_kernel
        // reads column target_token_stride-1 dynamically.
        sampler_inputs.token_ids =
            torch::zeros({static_cast<int64_t>(total_batch_size), 2},
                         torch::TensorOptions().dtype(torch::kInt32).device(model_output.logits.device()));
    } else {
        // The sampler already needs token history on device. Fill every proposal
        // slot once for all score rows, then let each row's sequence length expose
        // exactly proposals [0, score_position).
        auto token_ids_gpu = sampler_inputs.token_ids.to(torch::kCUDA, /*non_blocking=*/true);
        auto histories     = token_ids_gpu.view({batch_size, rows, static_cast<int64_t>(sampler_inputs.step + 1)});
        auto proposals     = draft_token_ids.to(torch::kCUDA, /*non_blocking=*/true)
                             .contiguous()
                             .view({batch_size, 1, gamma})
                             .expand({batch_size, rows, gamma});
        auto base_lengths = sampler_inputs.sequence_lengths.view({batch_size, rows})
                                .select(1, 0)
                                .to(torch::Device(torch::kCUDA), torch::kLong, /*non_blocking=*/true)
                                .view({batch_size, 1, 1});
        auto proposal_offsets =
            torch::arange(gamma, torch::TensorOptions().dtype(torch::kLong).device(torch::Device(torch::kCUDA)))
                .view({1, 1, gamma});
        auto proposal_columns    = (base_lengths + proposal_offsets).expand({batch_size, rows, gamma});
        histories.scatter_(2, proposal_columns, proposals);
        sampler_inputs.token_ids = std::move(token_ids_gpu);
    }

    // lm_head shards may contain TP-alignment padding. Synthetic columns must
    // not participate in target sampling or the rejection distribution.
    auto narrowed_logits = model_output.logits.narrow(1, 0, static_cast<int64_t>(vocab_size_));
    sampler_inputs.logits =
        need_preserve_logits ? narrowed_logits.contiguous().clone() : narrowed_logits.contiguous();
    if (spec_logits_result.has_active_processor) {
        // The runner uploads packed masks on its own (worker) stream; order this
        // stream's mask application after the uploads, then apply on GPU.
        if (spec_logits_result.ready_event) {
            spec_logits_result.ready_event->block(cuda_graph::graphGetCurrentStream());
        }
        SpecLogitsVerifyRunner::applyMaskToLogits(sampler_inputs.logits, spec_logits_result, sampler_inputs.vocab_size);
    }

    // TODO(async): debug formatting is CPU-only. Keep the .cpu() explicit
    // and do not route this through the model-input fast path.
    RTP_LLM_LOG_DEBUG("sampler inputs logits [%s]",
                      tensorDebugStringWithData<float>(sampler_inputs.logits.cpu(), 10).c_str());

    RTP_LLM_LOG_DEBUG("gatherSamplerInput done");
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
    model_input.input_lengths_host.reset();
    model_input.prefix_lengths_host.reset();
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
    const bool device_positions = model_input.has_pending_async_bookkeeping
                                  || std::any_of(streams.begin(), streams.end(), [](const auto& stream) {
                                         return stream->hasMtpCacheSnapshot() || stream->hasPendingAsyncBookkeeping();
                                     });
#if USING_CUDA
    if (!streams.empty()) {
        std::optional<at::Device> cuda_device;
        bool                      has_device_row = false;
        for (const auto& stream : streams) {
            const auto state = stream->getMtpAsyncDeviceState();
            if (state.propose_tokens_gpu.defined() && state.propose_tokens_gpu.is_cuda()) {
                cuda_device    = state.propose_tokens_gpu.device();
                has_device_row = true;
                break;
            }
            if (state.next_seq_len_gpu.defined() && state.next_seq_len_gpu.is_cuda()) {
                cuda_device    = state.next_seq_len_gpu.device();
                has_device_row = true;
                break;
            }
            if (stream->hasMtpCacheSnapshot()) {
                has_device_row = true;
            }
        }
        if (has_device_row && cuda_device.has_value()) {
            std::vector<mtp_device_kernels::DecodeDraftRowDesc> rows;
            std::vector<torch::Tensor>                          keep_alive;
            rows.reserve(batch_size);

            bool has_missing_seq_len = false;
            for (const auto& stream : streams) {
                const auto state = stream->getMtpAsyncDeviceState();
                if (!state.propose_tokens_gpu.defined() || !state.propose_tokens_gpu.is_cuda()
                    || !state.next_seq_len_gpu.defined() || !state.next_seq_len_gpu.is_cuda()) {
                    has_missing_seq_len = true;
                    break;
                }
            }

            torch::Tensor host_seq_cpu;
            if (has_missing_seq_len && model_input.sequence_lengths.defined()
                && model_input.sequence_lengths.numel() >= static_cast<int64_t>(batch_size)) {
                host_seq_cpu = model_input.sequence_lengths.is_cpu() ?
                                   model_input.sequence_lengths.to(torch::kInt32).contiguous() :
                                   model_input.sequence_lengths.cpu().to(torch::kInt32).contiguous();
            }

            const bool can_write_input_len =
                model_input.input_lengths.defined() && model_input.input_lengths.is_cpu()
                && (model_input.input_lengths.scalar_type() == torch::kInt32
                    || model_input.input_lengths.scalar_type() == torch::kInt64)
                && model_input.input_lengths.numel() == static_cast<int64_t>(batch_size);
            torch::Tensor host_in_len_cpu;
            if (can_write_input_len) {
                host_in_len_cpu = model_input.input_lengths.contiguous();
            }

            size_t row = 0;
            for (const auto& stream : streams) {
                const auto                             state = stream->getMtpAsyncDeviceState();
                mtp_device_kernels::DecodeDraftRowDesc desc{};
                const bool                             has_dev_propose =
                    state.propose_tokens_gpu.defined() && state.propose_tokens_gpu.is_cuda();
                const bool has_dev_seq =
                    state.next_seq_len_gpu.defined() && state.next_seq_len_gpu.is_cuda();

                if (!has_dev_propose || !has_dev_seq) {
                    RTP_LLM_CHECK_WITH_INFO(!stream->hasPendingAsyncBookkeeping() && !stream->hasMtpCacheSnapshot(),
                                            "pending MTP draft requires published proposals and lengths");
                }

                if (has_dev_propose) {
                    host_holder.hold(state.propose_tokens_gpu);
                    keep_alive.push_back(state.propose_tokens_gpu);
                    desc.propose_ptr =
                        extractLastColumnScalarPtr(state.propose_tokens_gpu, keep_alive, desc.propose_is_i64);
                } else {
                    auto proposal = pickOneStepDraftToken(stream);
                    RTP_LLM_CHECK_WITH_INFO(proposal.defined() && proposal.numel() >= 1,
                                            "missing draft proposal token for MTP decode stream %ld",
                                            stream->streamId());
                    if (proposal.is_cuda() && proposal.device() == *cuda_device) {
                        host_holder.hold(proposal);
                        keep_alive.push_back(proposal);
                        desc.propose_ptr = extractLastColumnScalarPtr(proposal, keep_alive, desc.propose_is_i64);
                    } else {
                        auto cpu_proposal = proposal.to(torch::kCPU, torch::kInt32).contiguous();
                        desc.host_token   = cpu_proposal.data_ptr<int32_t>()[0];
                    }
                }

                if (has_dev_seq) {
                    host_holder.hold(state.next_seq_len_gpu);
                    keep_alive.push_back(state.next_seq_len_gpu);
                    RTP_LLM_CHECK_WITH_INFO(
                        state.next_seq_len_gpu.numel() == 1
                            && (state.next_seq_len_gpu.scalar_type() == torch::kInt32
                                || state.next_seq_len_gpu.scalar_type() == torch::kInt64),
                        "expected scalar int32/int64 next_seq_len_gpu");
                    desc.seq_len_is_i64   = (state.next_seq_len_gpu.scalar_type() == torch::kInt64) ? 1 : 0;
                    desc.next_seq_len_ptr = state.next_seq_len_gpu.data_ptr();
                } else {
                    RTP_LLM_CHECK_WITH_INFO(host_seq_cpu.defined()
                                                && row < static_cast<size_t>(host_seq_cpu.numel()),
                                            "missing host sequence_lengths row for idle MTP decode stream");
                    desc.host_seq_len = host_seq_cpu.data_ptr<int32_t>()[row];
                }

                if (can_write_input_len) {
                    desc.host_input_len = host_in_len_cpu.scalar_type() == torch::kInt64 ?
                                              static_cast<int32_t>(host_in_len_cpu.data_ptr<int64_t>()[row]) :
                                              host_in_len_cpu.data_ptr<int32_t>()[row];
                }

                rows.push_back(desc);
                ++row;
            }

            const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(*cuda_device);
            model_input.combo_tokens      = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input.sequence_lengths  = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input.prefix_lengths    = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input.lm_output_indexes = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);

            torch::Tensor* out_input_len_ptr = nullptr;
            if (can_write_input_len) {
                model_input.input_lengths = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
                out_input_len_ptr         = &model_input.input_lengths;
            } else {
                model_input.input_lengths = toCudaInt32(model_input.input_lengths, host_holder);
            }

            const size_t         factor = model_input_gatherer_config_.position_id_len_factor;
            std::vector<int32_t> pos_offsets;
            bool                 any_nonzero_offset = false;
            torch::Tensor*       out_pos_ptr        = nullptr;
            if (device_positions && model_input.combo_position_ids.defined()) {
                RTP_LLM_CHECK_WITH_INFO(factor > 0 && model_input.combo_position_ids.numel() % factor == 0,
                                        "MTP target verify position ids must contain complete position rows");
                RTP_LLM_CHECK_WITH_INFO(model_input.combo_position_ids.numel() / factor == batch_size,
                                        "MTP target verify position batch mismatch");
                any_nonzero_offset = collectStreamPositionOffsets(streams, factor, pos_offsets);
                model_input.combo_position_ids =
                    torch::empty({static_cast<int64_t>(batch_size * factor)}, cuda_i32);
                out_pos_ptr = &model_input.combo_position_ids;
            }

            for (const auto& t : keep_alive) {
                host_holder.hold(t);
            }
            mtp_device_kernels::invokeMtpPrepareDecodeDraftInput(
                rows,
                static_cast<int>(factor),
                any_nonzero_offset ? &pos_offsets : nullptr,
                model_input.combo_tokens,
                model_input.sequence_lengths,
                model_input.prefix_lengths,
                out_input_len_ptr,
                model_input.lm_output_indexes,
                out_pos_ptr,
                &pinned_scratch_);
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
#if USING_CUDA
    if (model_input.sequence_lengths.defined() && model_input.sequence_lengths.is_cuda()
        && model_input.sequence_lengths.scalar_type() == torch::kInt32 && draft_token_ids.defined()
        && draft_token_ids.is_cuda()
        && (!model_input.combo_position_ids.defined()
            || (model_input.combo_position_ids.is_cuda()
                && model_input.combo_position_ids.scalar_type() == torch::kInt32))) {
        auto flat_tokens             = draft_token_ids.reshape({-1});
        model_input.combo_tokens     = (flat_tokens.scalar_type() == torch::kInt32) ?
                                           std::move(flat_tokens) :
                                           flat_tokens.to(torch::kInt32);
        model_input.last_hidden_states = model_output.all_hidden_states;
        auto out_seq_len               = torch::empty_like(model_input.sequence_lengths);
        auto out_pos                   = model_input.combo_position_ids.defined() ?
                                             torch::empty_like(model_input.combo_position_ids) :
                                             torch::Tensor();
        mtp_device_kernels::invokeMtpAdvanceDraftInput(
            model_input.sequence_lengths.contiguous(),
            model_input.combo_position_ids.defined() ? model_input.combo_position_ids.contiguous() : torch::Tensor(),
            out_seq_len,
            out_pos);
        model_input.sequence_lengths = std::move(out_seq_len);
        if (out_pos.defined()) {
            model_input.combo_position_ids = std::move(out_pos);
        }
        return;
    }
#endif
    mtp::advanceDraftInput(model_input, model_output.all_hidden_states, draft_token_ids);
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
    torch::Tensor next_text_tokens_mask;
    if (model_input.text_tokens_mask.defined()) {
        next_text_tokens_mask = torch::ones({static_cast<int64_t>(batch_size)}, torch::kInt32);
    }
    size_t row = 0;
    for (const auto& stream : all_streams) {
        const bool middle_chunk = stream->isMiddleChunk();
        for (int stream_row = 0; stream_row < stream->nextBatchSize(); ++stream_row, ++row) {
            if (middle_chunk) {
                tail_tokens.narrow(0, row, 1).fill_(stream->nextChunkBoundaryToken());
                if (next_text_tokens_mask.defined()) {
                    next_text_tokens_mask.data_ptr<int32_t>()[row] = stream->nextChunkBoundaryTextTokenMask();
                }
            }
            if (next_position_ids.defined()) {
                auto* positions = next_position_ids.data_ptr<int>() + row * position_id_len_factor;
                stream->generateNextPositionId(positions);
            }
        }
    }
    const bool need_host_input_lengths =
        (model_input.text_tokens_mask.defined() && model_input.text_tokens_mask.numel() > 0)
        || (model_input.multimodal_features.has_value() && !model_input.multimodal_features->empty());
    const torch::Tensor saved_input_lengths = model_input.input_lengths;
    const bool          swapped_to_host_lengths =
        need_host_input_lengths && model_input.input_lengths.defined() && model_input.input_lengths.is_cuda()
        && model_input.input_lengths_host.defined() && model_input.input_lengths_host.is_cpu()
        && model_input.input_lengths_host.numel() == model_input.input_lengths.numel();
    if (swapped_to_host_lengths) {
        model_input.input_lengths = model_input.input_lengths_host;
    }
    mtp::prepareDraftPrefillAfterTargetPrefill(model_input,
                                               model_output.all_hidden_states,
                                               tail_tokens,
                                               next_position_ids,
                                               position_id_len_factor,
                                               host_holder,
                                               next_text_tokens_mask);
    if (swapped_to_host_lengths) {
        model_input.input_lengths = saved_input_lengths;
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

mtp::DSparkRoundState MtpBatchStreamProcessor::buildDSparkRoundState(const StreamGroups&   stream_groups,
                                                                     const GptModelInputs& model_input,
                                                                     TensorHolder&         host_holder) const {
    if (stream_groups.size() == 0) {
        return {};
    }
    // A freshly handed-over PD stream carries its first generated token and
    // prompt length in the same fields, so new and old streams take one
    // identical path here.
    auto [anchors, committed_ends] = dsparkRoundHeadState(stream_groups, model_input, host_holder);
    auto position_bases            = collectDSparkPositionBases(stream_groups, host_holder);
    return {std::move(anchors), std::move(committed_ends), std::move(position_bases), model_input.engram_token_windows};
}

void MtpBatchStreamProcessor::prepareDSparkProposeModelInput(const mtp::DSparkRoundState& round_state,
                                                             GptModelInputs&              model_input,
                                                             TensorHolder&                host_holder) {
    if (!round_state.anchors.defined() || round_state.anchors.numel() == 0) {
        return;
    }
    model_input.input_lengths_host.reset();
    model_input.prefix_lengths_host.reset();
    mtp::prepareDSparkProposeInput(model_input,
                                   round_state,
                                   propose_step_,
                                   dspark_mask_token_id_,
                                   dspark_sample_from_anchor_,
                                   dspark_propose_input_buffers_,
                                   host_holder);
}

void MtpBatchStreamProcessor::prepareDSparkTargetVerifyModelInput(const mtp::DSparkRoundState& round_state,
                                                                  GptModelInputs&              model_input,
                                                                  const torch::Tensor&         proposals,
                                                                  TensorHolder&                host_holder) {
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

void MtpBatchStreamProcessor::expandDecodeTargetVerifyPositionIds(GptModelInputs& model_input,
                                                                  size_t          batch_size,
                                                                  size_t          effective_propose_step) const {
    if (!model_input.combo_position_ids.defined() || model_input.combo_position_ids.numel() == 0) {
        return;
    }
    const size_t  active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
    const int64_t factor              = static_cast<int64_t>(model_input_gatherer_config_.position_id_len_factor);
    const int64_t bs                  = static_cast<int64_t>(batch_size);
    const int64_t verify_width        = static_cast<int64_t>(active_propose_step + 1);
    if (factor <= 0 || bs <= 0 || verify_width <= 1) {
        return;
    }
    if (model_input.combo_position_ids.numel() == bs * verify_width * factor) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(model_input.combo_position_ids.numel() == bs * factor,
                            "MTP decode target-prepare position shape mismatch: got %ld, expected %ld "
                            "(batch=%ld, factor=%ld)",
                            model_input.combo_position_ids.numel(),
                            bs * factor,
                            bs,
                            factor);
    if (model_input.combo_position_ids.is_cuda()) {
#if USING_CUDA
        if (model_input.combo_position_ids.scalar_type() == torch::kInt32) {
            auto out_pos = torch::empty(
                {bs * verify_width * factor},
                torch::TensorOptions().dtype(torch::kInt32).device(model_input.combo_position_ids.device()));
            mtp_device_kernels::invokeMtpExpandPositionIdsFromStep0(
                model_input.combo_position_ids.contiguous(),
                static_cast<int>(bs),
                static_cast<int>(verify_width),
                static_cast<int>(factor),
                out_pos);
            model_input.combo_position_ids = std::move(out_pos);
            return;
        }
#endif
        auto bases = model_input.combo_position_ids.reshape({bs, factor});
        model_input.combo_position_ids = mtp::expandDSparkPositionIds(bases, verify_width);
        return;
    }

    auto src = model_input.combo_position_ids.to(torch::kInt32).contiguous();
    auto dst = torch::empty({bs * verify_width * factor}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    const int32_t* src_ptr = src.data_ptr<int32_t>();
    int32_t*       dst_ptr = dst.data_ptr<int32_t>();
    for (int64_t b = 0; b < bs; ++b) {
        const int32_t* base_row = src_ptr + b * factor;
        for (int64_t step = 0; step < verify_width; ++step) {
            int32_t* out_row = dst_ptr + (b * verify_width + step) * factor;
            for (int64_t d = 0; d < factor; ++d) {
                out_row[d] = base_row[d] + static_cast<int32_t>(step);
            }
        }
    }
    model_input.combo_position_ids = std::move(dst);
}

void MtpBatchStreamProcessor::updateDecodePostDSparkCommitInput(GptModelInputs&      model_input,
                                                                const torch::Tensor& target_features,
                                                                size_t               batch_size) {
    const int64_t verify_width = propose_step_ + 1;
    RTP_LLM_CHECK_WITH_INFO(target_features.defined(),
                            "dspark decode tail: target MTP hidden buffer did not provide aux features");
    RTP_LLM_CHECK_WITH_INFO(target_features.size(0) == static_cast<int64_t>(batch_size) * verify_width,
                            "dspark decode tail: aux rows %ld != batch*verify_width %ld",
                            target_features.size(0),
                            static_cast<int64_t>(batch_size) * verify_width);

    /** Dense decode COMMIT reuses the target verify geometry verbatim: combo_tokens remains
     * [anchor, p1, ..., p_gamma], independent of rejection, and later rounds overwrite rows beyond
     * the accepted prefix. Restore the decode flag cleared after target forward and bind the
     * rank-local features. */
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
    TensorHolder&                                host_holder,
    size_t                                       effective_propose_step,
    const torch::Tensor&                         precomputed_lm_output_indexes) {
    model_input.is_draft_extend = true;
    model_input.input_lengths_host.reset();
    model_input.prefix_lengths_host.reset();
    const size_t active_propose_step =
        effective_propose_step > 0 ? effective_propose_step : static_cast<size_t>(propose_step_);
#if USING_CUDA
    const auto layout = draftInputLayout();
    const auto& accept_len    = speculative_sampler_output.accept_len;
    const auto& accept_tokens = speculative_sampler_output.accept_tokens;
    const int64_t expected_rows = static_cast<int64_t>(batch_size) * (active_propose_step + 1);
    if (layout == mtp::DraftInputLayout::FIXED_WIDTH && batch_size > 0 && accept_len.defined() && accept_len.is_cuda()
        && accept_len.numel() == static_cast<int64_t>(batch_size) && accept_tokens.defined()
        && accept_tokens.is_cuda() && accept_tokens.numel() == expected_rows
        && model_output.all_hidden_states.defined() && model_input.input_lengths.defined()
        && model_input.input_lengths.is_cuda() && model_input.prefix_lengths.defined()
        && model_input.prefix_lengths.is_cuda()) {
        auto flat_tokens         = accept_tokens.reshape({-1});
        model_input.combo_tokens = (flat_tokens.scalar_type() == torch::kInt32) ?
                                       std::move(flat_tokens) :
                                       flat_tokens.to(torch::kInt32);
        if (precomputed_lm_output_indexes.defined() && precomputed_lm_output_indexes.is_cuda()
            && precomputed_lm_output_indexes.is_contiguous()
            && precomputed_lm_output_indexes.scalar_type() == torch::kInt32
            && precomputed_lm_output_indexes.numel() == static_cast<int64_t>(batch_size)) {
            model_input.lm_output_indexes = precomputed_lm_output_indexes;
        } else {
            model_input.lm_output_indexes = torch::empty(
                {static_cast<int64_t>(batch_size)},
                torch::TensorOptions().dtype(torch::kInt32).device(accept_len.device()));
            mtp_device_kernels::invokeMtpBuildFixedWidthDraftOutputIndexes(
                accept_len.contiguous(), static_cast<int>(active_propose_step + 1), model_input.lm_output_indexes);
        }
        model_input.last_hidden_states = model_output.all_hidden_states;
        hidden_states_d_t              = model_output.all_hidden_states;
        model_input.is_target_verify   = false;
        return;
    }
#endif
    mtp::prepareDraftPrefillAfterVerify(model_input,
                                        model_output.all_hidden_states,
                                        speculative_sampler_output,
                                        batch_size,
                                        static_cast<int64_t>(active_propose_step),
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
    draft_token_probs_list.reserve(batch_size);
    draft_token_id_slices.reserve(batch_size);
    bool any_missing_probs = false;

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
        if (use_dev_probs) {
            draft_token_probs_list.push_back(dev_probs);
        } else if (sp_output_buffer && sp_output_buffer->all_probs.defined()) {
            draft_token_probs_list.push_back(sp_output_buffer->all_probs);
        } else {
            any_missing_probs = true;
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

    if (any_missing_probs || draft_token_probs_list.size() != batch_size) {
        draft_token_probs_d_t                         = torch::Tensor();
        draft_sampler_output.all_probs                = torch::Tensor();
        draft_sampler_output.token_ids_are_point_mass = true;
    } else {
        draft_token_probs_d_t                         = torch::stack(draft_token_probs_list, 0).contiguous();
        draft_sampler_output.all_probs                = draft_token_probs_d_t;
        draft_sampler_output.token_ids_are_point_mass = false;
    }
    draft_sampler_output.token_ids = std::move(draft_token_ids);
}

void MtpBatchStreamProcessor::updateMultiStepDraftSamplerOutput(const StreamGroups&         stream_groups,
                                                                SamplerOutput&              draft_sampler_output,
                                                                torch::Tensor&              draft_token_ids_d_t,
                                                                torch::Tensor&              spec_token_ids_d_t,
                                                                torch::Tensor&              draft_token_probs_d_t,
                                                                std::vector<torch::Tensor>& draft_token_probs_list,
                                                                bool                        zero_copy_greedy_slice) {
    if (draft_token_probs_list.empty()) {
        draft_token_probs_d_t                         = torch::Tensor();
        draft_sampler_output.all_probs                = torch::Tensor();
        draft_sampler_output.token_ids_are_point_mass = true;
    } else {
        std::vector<torch::Tensor> prev_draft_token_probs_list;
        bool                       missing_prev_probs = false;
        for (const auto& stream : stream_groups.allStreams()) {
            auto sp_output_buffer = stream->getSPOutputBuffer();
            // Prefer device-state draft_all_probs (see comment in
            // updateOneStepDraftSamplerOutput for the same fallback contract).
            const auto& dev_probs = stream->getDraftAllProbsGpu();
            if (useMtpDeviceState() && dev_probs.defined()) {
                prev_draft_token_probs_list.push_back(dev_probs);
            } else if (sp_output_buffer && sp_output_buffer->all_probs.defined()) {
                prev_draft_token_probs_list.push_back(sp_output_buffer->all_probs);
            } else {
                missing_prev_probs = true;
                break;
            }
        }
        if (missing_prev_probs || prev_draft_token_probs_list.empty()) {
            draft_token_probs_d_t                         = torch::Tensor();
            draft_sampler_output.all_probs                = torch::Tensor();
            draft_sampler_output.token_ids_are_point_mass = true;
        } else {
            auto pre_draft_token_probs = torch::stack(prev_draft_token_probs_list, 0).contiguous();
            draft_token_probs_list.insert(draft_token_probs_list.begin(), pre_draft_token_probs);
            draft_token_probs_d_t                         = torch::cat(draft_token_probs_list, 1).contiguous();
            draft_sampler_output.all_probs                = draft_token_probs_d_t;
            draft_sampler_output.token_ids_are_point_mass = false;
        }
    }

    // draft_token_ids_d_t = draft_token_ids_d_t[:, 1:]
    spec_token_ids_d_t =
        zero_copy_greedy_slice ? draft_token_ids_d_t.slice(1, 1) : draft_token_ids_d_t.slice(1, 1).contiguous();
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

        const int32_t offset =
            stream->generateConfig()->return_logprobs && !stream->hasLogprobsContentStarted() ? 1 : 0;
        const int32_t count   = 1 - offset;
        auto          compact = gatherMtpTargetLogprobs(
            stream, target_logprobs, target_row_offset, next_batch_size, count, new_tokens.narrow(1, offset, count));
        StreamSpecUpdateInfo update{
            new_tokens, 1, torch::Tensor(), std::move(last_hidden_states), std::move(propose_all_probs)};
        update.token_logprobs        = std::move(compact.token_logprobs);
        update.top_logprob_token_ids = std::move(compact.top_logprob_token_ids);
        update.top_logprobs          = std::move(compact.top_logprobs);
        update.logprobs_offset       = offset;
        spec_update_infos.push_back(std::move(update));
        if (stream->generateConfig()->return_logprobs)
            target_row_offset += next_batch_size * count;

        batch_idx_in += cur_batch_size;
        batch_idx_out += next_batch_size;
        token_offset += token_size;
    }
}

void MtpBatchStreamProcessor::prepareDecodeSpecUpdateInfo(
    const StreamGroups&                          stream_groups,
    const speculative::SpeculativeSamplerOutput& spec_decode_output,
    const MergedOutput&                          draft_prefill_output,
    MtpTargetLogprobs&                           target_logprobs,
    std::vector<StreamSpecUpdateInfo>&           spec_update_infos,
    size_t                                       effective_propose_step,
    bool                                         fixed_width_hidden_rows) const {
    const size_t active_propose_step =
        effective_propose_step > 0 ? effective_propose_step : static_cast<size_t>(propose_step_);
    finalizeDecodeTargetLogprobs(stream_groups, spec_decode_output, target_logprobs, active_propose_step);
    const auto  accepted      = mtp::getHostAcceptedTokens(spec_decode_output);
    const auto& accept_len    = accepted.lengths;
    const auto& accept_tokens = accepted.token_ids;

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
        if (draft_sampler_output.all_probs.defined()) {
            propose_all_probs =
                draft_sampler_output.all_probs.narrow(0, batch_idx_out, next_batch_size).to(torch::kCUDA).clone();
        }

        // This scalar read runs on the bookkeeping worker after accept_len is
        // ready, so it does not sync the main thread. Move to main thread only
        // after replacing .item() with a device-side index.
        int cur_accept_len = accept_len[batch_idx_out].item<int>();

        torch::Tensor last_hidden_states;
        if (active_propose_step > 1 && !is_block_draft_) {
            last_hidden_states =
                cloneHiddenSlice(draft_model_output.all_hidden_states, token_offset + cur_accept_len - 1, 1);
        }

        torch::Tensor accept_tokens_tensor =
            accept_tokens.narrow(0, batch_idx_out, next_batch_size).narrow(1, 0, cur_accept_len).contiguous();
        StreamSpecUpdateInfo spec_update_info{accept_tokens_tensor,
                                              cur_accept_len,
                                              torch::Tensor(),
                                              std::move(last_hidden_states),
                                              std::move(propose_all_probs)};
        spec_update_info.speculative_propose_step = static_cast<int>(active_propose_step);
        spec_update_info.accepted_draft_tokens    = std::max(0, cur_accept_len - 1);
        // Per-stream verify errors from SpecLogitsVerifyRunner ride the update
        // path so grammar/think mask failures reach the stream (main #1006).
        const size_t stream_idx = spec_update_infos.size();
        if (stream_idx < spec_decode_output.processor_errors.size()) {
            spec_update_info.error_info = spec_decode_output.processor_errors[stream_idx];
        }
        const int32_t offset                   = stream->generateConfig()->return_logprobs ?
                                                     stream->logprobsContentOffset(accept_tokens_tensor, cur_accept_len) :
                                                     0;
        const int32_t count                    = cur_accept_len - offset;
        auto          compact                  = gatherMtpTargetLogprobs(stream,
                                               target_logprobs,
                                               target_row_offset,
                                               next_batch_size,
                                               count,
                                               accept_tokens_tensor.narrow(1, offset, count));
        spec_update_info.token_logprobs        = std::move(compact.token_logprobs);
        spec_update_info.top_logprob_token_ids = std::move(compact.top_logprob_token_ids);
        spec_update_info.top_logprobs          = std::move(compact.top_logprobs);
        spec_update_info.logprobs_offset       = offset;
        spec_update_infos.push_back(std::move(spec_update_info));
        if (stream->generateConfig()->return_logprobs)
            target_row_offset += next_batch_size * count;

        // Draft hidden layout differs per mode: the device-state path and F6-A
        // merged verify+draft-prefill graph keep a dense (active_propose_step+1)
        // rows/stream layout, while the default sync path compacts draft inputs
        // (and thus hidden rows) to accept_len.
        token_offset += (fixed_width_hidden_rows || draftInputLayout() == mtp::DraftInputLayout::FIXED_WIDTH) ?
                            (active_propose_step + 1) :
                            cur_accept_len;
        batch_idx_in += cur_batch_size;
        batch_idx_out += next_batch_size;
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
    auto pick_hidden_states = [](const GenerateStreamPtr& stream) -> torch::Tensor {
        auto dev = stream->getLastHiddenStatesGpu();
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

void MtpBatchStreamProcessor::finalizeDecodeTargetLogprobs(
    const StreamGroups&                          stream_groups,
    const speculative::SpeculativeSamplerOutput& spec_decode_output,
    MtpTargetLogprobs&                           target_logprobs,
    size_t                                       effective_propose_step) const {
    if (!target_logprobs.defined() || target_logprobs.finalized()) {
        return;
    }

    const size_t active_propose_step =
        effective_propose_step > 0 ? effective_propose_step : static_cast<size_t>(propose_step_);
    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    const auto accepted  = mtp::getHostAcceptedTokens(spec_decode_output);
    auto       selection = collectAcceptedMtpLogprobRows(stream_groups,
                                                   accepted.lengths,
                                                   accepted.token_ids,
                                                   static_cast<int64_t>(active_propose_step + 1),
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
