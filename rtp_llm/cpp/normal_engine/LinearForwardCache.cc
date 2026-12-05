#include "rtp_llm/cpp/normal_engine/LinearForwardCache.h"

#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace rtp_llm {
namespace {

absl::Status syncBanks(GptModelInputs& input,
                       const ParallelismConfig& parallelism,
                       const CacheConfig& config,
                       absl::Status status) {
    if (parallelism.tp_size <= 1) {
        return status;
    }
    for (const auto& group : config.groups()) {
        if (!group.policy.supportsPrivateLinearChunks()) {
            continue;
        }
        auto control = torch::zeros({2}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
        auto* values = control.data_ptr<int32_t>();
        if (parallelism.tp_rank == 0) {
            values[0] = status.ok();
            values[1] = input.linear_work_banks.count(group.tag);
        }
        execBroadcastCpu({{control}, 0});
        if (!values[0]) {
            return status.ok() ? absl::FailedPreconditionError("TP root failed to stage private LINEAR work") : status;
        }
        if (values[1]) {
            auto& banks = input.linear_work_banks[group.tag];
            if (parallelism.tp_rank != 0) {
                banks = torch::empty({input.input_lengths.size(0), 2},
                                     torch::TensorOptions(torch::kInt32).pinned_memory(true));
            }
            execBroadcastCpu({{banks}, 0});
        }
    }
    return status;
}

absl::Status beginRow(GptModelInputs& input,
                      ForwardCacheCompletion& completion,
                      const std::string& tag,
                      const std::shared_ptr<LinearChunkState>& state,
                      size_t row,
                      size_t begin,
                      size_t end,
                      bool checkpoint) {
    if (state->committedTokens() != begin) {
        return absl::FailedPreconditionError("private LINEAR state does not match the request prefix");
    }
    auto& banks = input.linear_work_banks[tag];
    if (!banks.defined()) {
        banks = torch::zeros({input.input_lengths.size(0), 2},
                              torch::TensorOptions(torch::kInt32).pinned_memory(true));
    }
    auto& chunks = completion.owners().chunks;
    std::string ticket_tag = tag;
    chunks.reserve(chunks.size() + 1);
    auto write = state->begin(end, checkpoint);
    if (!write) {
        return absl::FailedPreconditionError("private LINEAR state already has pending work");
    }
    auto& chunk = chunks.emplace_back(ForwardCacheOwners::Chunk{state, std::move(*write), row, std::move(ticket_tag)});
    auto* ids = banks.data_ptr<int32_t>() + row * 2;
    ids[0] = chunk.write.read ? *chunk.write.read : 0;
    ids[1] = *chunk.write.write;
    return absl::OkStatus();
}

}  // namespace

void syncLinearCopies(std::vector<TaggedBlockIdPair>& copies,
                      const CacheConfig& config,
                      const ParallelismConfig& parallelism) {
    if (parallelism.tp_size <= 1) {
        return;
    }
    for (const auto& group : config.groups()) {
        if (!group.policy.supportsPrivateLinearChunks()) {
            continue;
        }
        std::vector<int32_t> wire;
        if (parallelism.tp_rank == 0) {
            for (const auto& copy : copies) {
                if (copy.tag == group.tag) {
                    wire.push_back(copy.src);
                    wire.push_back(copy.dst);
                }
            }
        }
        const auto options = torch::TensorOptions(torch::kInt32).pinned_memory(true);
        auto size = torch::full({1}, wire.size(), options);
        execBroadcastCpu({{size}, 0});
        const auto count = *size.const_data_ptr<int32_t>();
        if (count == 0) {
            continue;
        }
        auto pairs = torch::empty({count}, options);
        auto* ids = pairs.data_ptr<int32_t>();
        if (parallelism.tp_rank == 0) {
            std::copy(wire.begin(), wire.end(), ids);
        }
        execBroadcastCpu({{pairs}, 0});
        if (parallelism.tp_rank != 0) {
            for (int i = 0; i < count; i += 2) {
                copies.push_back({group.tag, ids[i], ids[i + 1]});
            }
        }
    }
}

bool hasHostMainGroup(const std::shared_ptr<KVCacheManager>& cache_manager) {
    if (cache_manager == nullptr) {
        return false;
    }
    const auto& groups = cache_manager->cacheConfig().groups();
    return std::any_of(groups.begin(), groups.end(), [](const auto& group) {
        return group.policy.host_prefix_source;
    });
}

absl::Status prepareLinearPrefill(GptModelInputs& input,
                                  const StreamGroups& groups,
                                  const ParallelismConfig& parallelism,
                                  KVCacheManager& manager,
                                  ForwardCacheCompletion& completion,
                                  std::vector<TaggedBlockIdPair>& copies) {
    if (!input.prefix_lengths.defined() || input.prefix_lengths.numel() == 0) {
        return absl::OkStatus();
    }
    const auto prepare = [&]() -> absl::Status {
        size_t row = groups.totalDecodeBatchSize();
        for (const auto& stream : groups.contextStreams()) {
            auto& cache = stream->streamCacheResource();
            const size_t begin = stream->prefixLength();
            const size_t end = begin + stream->currentChunkLen();
            for (const auto& [tag, states] : cache.kvCache().linearChunkStates()) {
                const bool checkpoint = cache.reuseCache() && LinearChunkState::isCheckpointEnd(
                    end, stream->seqLength(), cache.reuseBlockTokens(), manager.cacheConfig().reuse_cache_tail_blocks);
                for (size_t batch = 0; batch < states.size(); ++batch) {
                    RETURN_IF_STATUS_ERROR(beginRow(input, completion, tag, states[batch], row + batch, begin, end, checkpoint));
                    const auto& chunk = completion.owners().chunks.back();
                    const auto& writer = cache.resourceContext().linear_chunk_writers.at(tag);
                    RETURN_IF_STATUS_ERROR(writer(input, row + batch, chunk.write));
                    if (chunk.write.checkpoint) {
                        copies.push_back({tag, *chunk.write.write, *chunk.write.checkpoint});
                    }
                    if (stream->isLastChunk()) {
                        const auto& blocks = cache.kvCache().blocks(batch, tag);
                        const auto tail = (end - 1) / manager.cacheConfig().group(tag).seqSizePerBlock();
                        if (tail >= blocks.size() || blocks[tail] <= 0) {
                            return absl::FailedPreconditionError("LINEAR decode handoff requires a private tail page");
                        }
                        completion.owners().copy_destinations.push_back(manager.retainForwardDevicePage(tag, blocks[tail]));
                        copies.push_back({tag, *chunk.write.write, blocks[tail]});
                    }
                }
            }
            row += stream->currentBatchSize();
        }
        return absl::OkStatus();
    };
    RETURN_IF_STATUS_ERROR(syncBanks(input, parallelism, manager.cacheConfig(),
                                     parallelism.tp_rank == 0 ? prepare() : absl::OkStatus()));
    syncLinearCopies(copies, manager.cacheConfig(), parallelism);
    return absl::OkStatus();
}

absl::Status prepareLinearVerify(GptModelInputs& input,
                                  const StreamGroups& groups,
                                  const ParallelismConfig& parallelism,
                                  const CacheConfig& config,
                                  ForwardCacheCompletion& completion) {
    const bool enabled = std::any_of(config.groups().begin(), config.groups().end(), [](const auto& group) {
        return group.policy.supportsPrivateLinearChunks();
    });
    if (!enabled || input.is_fake_stream) {
        return absl::OkStatus();
    }
    const auto prepare = [&]() -> absl::Status {
        const auto begin = input.prefix_lengths.to(torch::kCPU, torch::kInt32).contiguous();
        const auto lengths = input.input_lengths.to(torch::kCPU, torch::kInt32).contiguous();
        const auto* prefixes = begin.const_data_ptr<int32_t>();
        const auto* widths = lengths.const_data_ptr<int32_t>();
        size_t row = 0;
        for (const auto& stream : groups.decodeStreams()) {
            const auto& cache = stream->streamCacheResource();
            for (const auto& group : config.groups()) {
                if (!group.policy.supportsPrivateLinearChunks()) {
                    continue;
                }
                const auto& all_states = cache.kvCache().linearChunkStates();
                const auto states = all_states.find(group.tag);
                if (states == all_states.end() || states->second.size() != 1 || prefixes[row] <= 0 || widths[row] <= 0) {
                    return absl::FailedPreconditionError("MTP verify requires one admitted private LINEAR state per row");
                }
                const size_t end = static_cast<size_t>(prefixes[row]) + widths[row];
                const size_t stride = cache.reuseBlockTokens();
                const bool checkpoint = cache.reuseCache() && end / stride > static_cast<size_t>(prefixes[row]) / stride;
                RETURN_IF_STATUS_ERROR(beginRow(input, completion, group.tag, states->second[0], row,
                                                prefixes[row], end, checkpoint));
                completion.owners().chunks.back().checkpoint_stride = stride;
            }
            ++row;
        }
        return absl::OkStatus();
    };
    return syncBanks(input, parallelism, config, parallelism.tp_rank == 0 ? prepare() : absl::OkStatus());
}

}  // namespace rtp_llm
