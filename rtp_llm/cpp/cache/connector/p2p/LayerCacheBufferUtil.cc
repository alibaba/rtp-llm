#include "rtp_llm/cpp/cache/connector/p2p/LayerCacheBufferUtil.h"

#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/LinearTpCacheLayout.h"
#include <exception>
#include <map>
#include <utility>

namespace rtp_llm {
namespace {
ErrorInfo conversionError(const std::string& message) {
    return ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED,
                     "LayerCacheBuffer conversion failed: " + message);
}

std::string bufferContext(const LayerCacheBuffer& buffer, int64_t key, int32_t block_id) {
    return "layer=" + std::to_string(buffer.getLayerId()) + " tag=" + buffer.cacheTag()
           + " cache_key=" + std::to_string(key) + " block_id=" + std::to_string(block_id);
}
// The same physical-tail/end-key projection used by ExecOps publication.
// A state block can cover multiple base keys even when transport CP is one.
std::map<size_t, size_t> stateProjection(const CacheGroupPolicy& policy, size_t span, size_t key_count) {
    const size_t             slots = key_count / span + (key_count % span != 0);
    std::map<size_t, size_t> result;
    // The group span already incorporates CP scaling. Do not compact it again.
    for (const auto& pair : buildCacheStorePlan(policy, slots, 0, true, 0, 1, span, key_count)) {
        result.emplace(static_cast<size_t>(pair.key_index), static_cast<size_t>(pair.offset_index));
    }
    return result;
}

ErrorResult<std::map<int64_t, int>> projectRouteBlocks(const KVCacheResource&     resource,
                                                       const std::string&         tag,
                                                       const std::string&         context,
                                                       const CacheGroupPolicy&    policy,
                                                       size_t                     group_tokens,
                                                       const std::vector<size_t>& logical_positions,
                                                       int                        cp_rank,
                                                       int                        cp_size,
                                                       size_t                     cache_key_tokens_per_block) try {
    const auto& keys   = resource.cacheKeys();
    const auto& blocks = resource.blocks(tag);
    if (cp_size <= 0 || cp_rank < 0 || cp_rank >= cp_size) {
        return conversionError(context + ": invalid CP rank/size");
    }
    const bool state_group = policy.group_type != CacheGroupType::FULL;
    if (state_group
        && (cache_key_tokens_per_block == 0 || group_tokens == 0 || group_tokens % cache_key_tokens_per_block != 0)) {
        return conversionError(context + ": invalid group/cache-key token stride");
    }
    std::map<int64_t, int> block_ids;
    const auto state_slots = state_group
                                 ? stateProjection(policy, group_tokens / cache_key_tokens_per_block, keys.size())
                                 : std::map<size_t, size_t>{};
    // An inactive or missing publication key fails the request.
    for (size_t pos : logical_positions) {
        const std::string pos_context = context + " logical_pos=" + std::to_string(pos);
        if (pos >= keys.size()) {
            return conversionError(pos_context
                                   + " cache_key=<missing> block_id=<missing>: logical position out of range");
        }
        std::optional<size_t> physical;
        if (state_group) {
            const auto it = state_slots.find(pos);
            if (it != state_slots.end()) {
                physical = it->second;
            }
        } else {
            physical = CPSlotMapper::physicalBlockPosition(policy, pos, keys.size(), cp_rank, cp_size);
        }
        const std::string key_context = pos_context + " cache_key=" + std::to_string(keys[pos]);
        if (!physical || *physical >= blocks.size()) {
            return conversionError(
                key_context + " block_id=<missing> physical_pos=" + (physical ? std::to_string(*physical) : "<missing>")
                + " key_tokens=" + std::to_string(cache_key_tokens_per_block)
                + " group_tokens=" + std::to_string(group_tokens) + ": required physical block is missing");
        }
        if (isNullBlockIdx(blocks[*physical]) || blocks[*physical] < 0) {
            return conversionError(key_context + " block_id=" + std::to_string(blocks[*physical])
                                   + " physical_pos=" + std::to_string(*physical)
                                   + " key_tokens=" + std::to_string(cache_key_tokens_per_block)
                                   + " group_tokens=" + std::to_string(group_tokens) + ": null/invalid block");
        }
        if (!block_ids.emplace(keys[pos], blocks[*physical]).second) {
            return conversionError(key_context + " block_id=" + std::to_string(blocks[*physical]) + ": duplicate cache key");
        }
    }
    return std::move(block_ids);
} catch (const std::exception& error) {
    return conversionError(context + ": " + error.what());
}

}  // namespace

ErrorResult<std::map<int64_t, int>>
LayerCacheBufferUtil::projectGroupRouteBlocks(const KVCacheResource&     resource,
                                              const GroupBase&           group,
                                              const std::vector<size_t>& positions,
                                              int                        cp_rank,
                                              int                        cp_size,
                                              size_t                     cache_key_tokens_per_block) {
    const std::string context = "tag=" + group.tag;
    return projectRouteBlocks(resource,
                              group.tag,
                              context,
                              group.policy,
                              group.seqSizePerBlock(),
                              positions,
                              cp_rank,
                              cp_size,
                              cache_key_tokens_per_block);
}

ErrorResult<std::map<int64_t, int>> LayerCacheBufferUtil::projectPipelineRouteBlocks(
    const KVCacheResource& resource, const TransferRoute& route, const std::vector<size_t>& positions) {
    const std::string context = "PP route=" + std::to_string(route.route_id) + " tag=" + route.cache_tag;
    return projectRouteBlocks(resource,
                              route.cache_tag,
                              context,
                              route.dst_group_policy,
                              route.group_tokens_per_block,
                              positions,
                              route.dst_physical_cp_rank,
                              route.dst_physical_cp_size,
                              route.cache_key_tokens_per_block);
}

ErrorResult<transfer::KeyBlockInfoMap>
LayerCacheBufferUtil::buildKeyBlockInfos(const std::shared_ptr<LayerBlockConverter>& converter,
                                         const std::shared_ptr<LayerCacheBuffer>&    buffer,
                                         int                                         partition_count,
                                         int                                         partition_id) {
    if (!converter || !buffer) {
        return conversionError("layer/tag/cache_key/block_id=<missing>: null converter or layer buffer");
    }
    const std::string context = "layer=" + std::to_string(buffer->getLayerId()) + " tag=" + buffer->cacheTag();
    if (partition_count <= 0 || partition_id < 0 || partition_id >= partition_count) {
        return conversionError(context + ": invalid head partition count=" + std::to_string(partition_count)
                               + " id=" + std::to_string(partition_id));
    }
    if (buffer->blockIdMap().empty()) {
        return conversionError(context + ": empty required block map");
    }
    transfer::KeyBlockInfoMap result;
    for (const auto& [key, block_id] : buffer->blockIdMap()) {
        const auto key_context = bufferContext(*buffer, key, block_id);
        if (block_id < 0 || isNullBlockIdx(block_id)) {
            return conversionError(key_context + ": null/invalid block");
        }
        std::vector<BlockInfo> parts;
        try {
            parts = converter->convertIndexToBuffer(
                buffer->getLayerId(), buffer->cacheTag(), block_id, partition_count, partition_id);
        } catch (const std::exception& error) {
            return conversionError(key_context + ": " + error.what());
        }
        if (parts.empty()) {
            return conversionError(key_context + ": converter returned no block info");
        }
        for (const auto& part : parts) {
            if (!part.addr || part.size_bytes == 0) {
                return conversionError(key_context + ": converter returned an invalid block info");
            }
        }
        transfer::KeyBlockInfo info;
        info.cache_key = key;
        info.blocks    = std::move(parts);
        result.emplace(key, std::make_shared<const transfer::KeyBlockInfo>(std::move(info)));
    }
    return std::move(result);
}

ErrorResult<transfer::KeyBlockInfoMap>
LayerCacheBufferUtil::buildKeyBlockInfosLinearQkv(const std::shared_ptr<LayerBlockConverter>& converter,
                                                  const std::shared_ptr<LayerCacheBuffer>&    buffer,
                                                  const PartitionSpec&                        partition,
                                                  const KVCacheSpec*                          spec) {
    if (!spec || spec->type != KVCacheSpecType::LinearAttention
        || spec->tp_transfer.mode != TpCacheTransferMode::LINEAR_QKV || partition.count <= 0 || partition.id < 0
        || partition.id >= partition.count) {
        return conversionError("missing or invalid local LINEAR_QKV transfer layout");
    }

    std::vector<LinearTpCacheSlice> slices;
    try {
        const auto& layout = spec->tp_transfer;
        slices             = linearTpCacheSlices(spec->k_block_size_bytes(),
                                     layout.q_row_bytes,
                                     layout.k_row_bytes,
                                     layout.v_row_bytes,
                                     layout.history_rows,
                                     static_cast<size_t>(partition.count),
                                     static_cast<size_t>(partition.id));
    } catch (const std::exception& error) {
        return conversionError("invalid LINEAR_QKV partition: " + std::string(error.what()));
    }

    auto whole_blocks = buildKeyBlockInfos(converter, buffer);
    if (!whole_blocks.ok()) {
        return whole_blocks.status();
    }
    transfer::KeyBlockInfoMap result;
    for (const auto& [key, info] : whole_blocks.value()) {
        const auto context = bufferContext(*buffer, key, buffer->getBlockId(key));
        if (info->blocks.size() != 1) {
            return conversionError(context + ": LINEAR_QKV requires one contiguous block");
        }
        const auto&            whole = info->blocks.front();
        transfer::KeyBlockInfo projected;
        projected.cache_key = key;
        projected.blocks.reserve(slices.size());
        for (const auto& slice : slices) {
            if (slice.destination_offset > whole.size_bytes
                || slice.bytes > whole.size_bytes - slice.destination_offset) {
                return conversionError(context + ": LINEAR_QKV segment out of bounds");
            }
            auto subspan       = whole;
            subspan.addr       = static_cast<char*>(whole.addr) + slice.destination_offset;
            subspan.size_bytes = slice.bytes;
            projected.blocks.push_back(subspan);
        }
        result.emplace(key, std::make_shared<const transfer::KeyBlockInfo>(std::move(projected)));
    }
    return std::move(result);
}

ErrorResult<transfer::KeyBlockInfoMap>
LayerCacheBufferUtil::buildKeyBlockInfosSliced(const std::shared_ptr<LayerBlockConverter>& converter,
                                               const std::shared_ptr<LayerCacheBuffer>&    buffer,
                                               int                                         partition_count,
                                               int                                         partition_id,
                                               const SliceSpec&                            slice,
                                               size_t                                      payload_bytes) {
    const std::string context =
        buffer ? "layer=" + std::to_string(buffer->getLayerId()) + " tag=" + buffer->cacheTag() : "layer/tag=<missing>";
    if (slice.count <= 0 || slice.index < 0 || slice.index >= slice.count
        || (slice.mode != CpBlockSliceMode::NONE && slice.mode != CpBlockSliceMode::EQUAL_BYTES
            && slice.mode != CpBlockSliceMode::PAYLOAD_BYTES)
        || (slice.mode == CpBlockSliceMode::NONE && slice.count != 1) || (slice.count > 1 && partition_count != 1)) {
        return conversionError(context
                               + ": invalid/incompatible slice mode=" + std::to_string(static_cast<int>(slice.mode))
                               + " count=" + std::to_string(slice.count) + " index=" + std::to_string(slice.index)
                               + " partition_count=" + std::to_string(partition_count));
    }
    auto blocks = buildKeyBlockInfos(converter, buffer, partition_count, partition_id);
    if (!blocks.ok() || slice.mode == CpBlockSliceMode::NONE || slice.count == 1) {
        return blocks;
    }
    const size_t              count = static_cast<size_t>(slice.count);
    const size_t              index = static_cast<size_t>(slice.index);
    transfer::KeyBlockInfoMap result;
    for (const auto& [key, info] : blocks.value()) {
        const auto key_context = bufferContext(*buffer, key, buffer->getBlockId(key));
        if (info->blocks.size() != 1) {
            return conversionError(key_context + ": expected one block part for CP slice");
        }
        auto         part  = info->blocks.front();
        const size_t bytes = slice.mode == CpBlockSliceMode::PAYLOAD_BYTES ? payload_bytes : part.size_bytes;
        if (bytes == 0 || bytes > part.size_bytes || bytes % count != 0) {
            return conversionError(key_context + ": invalid slice bytes=" + std::to_string(bytes) + " block_bytes="
                                   + std::to_string(part.size_bytes) + " count=" + std::to_string(count));
        }
        const size_t size = bytes / count;
        // index < count and bytes <= block size guarantee both operations cannot overflow.
        const size_t offset = size * index;
        if (offset > part.size_bytes || size > part.size_bytes - offset) {
            return conversionError(key_context + ": slice out of bounds");
        }
        part.addr       = static_cast<char*>(part.addr) + offset;
        part.size_bytes = size;
        transfer::KeyBlockInfo sliced;
        sliced.cache_key = key;
        sliced.blocks.push_back(part);
        result.emplace(key, std::make_shared<const transfer::KeyBlockInfo>(std::move(sliced)));
    }
    return std::move(result);
}
}  // namespace rtp_llm
