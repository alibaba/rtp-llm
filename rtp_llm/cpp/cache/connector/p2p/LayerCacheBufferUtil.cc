#include "rtp_llm/cpp/cache/connector/p2p/LayerCacheBufferUtil.h"

#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/LinearStateCacheTransfer.h"
#include "rtp_llm/cpp/cache/LinearTpCacheLayout.h"
#include <algorithm>
#include <exception>
#include <map>
#include <stdexcept>
#include <utility>

namespace rtp_llm {
ErrorInfo LayerCacheBufferUtil::prepareLinearStateWireBuffer(transfer::KeyBlockInfoMap& blocks,
                                                            const GroupBase* local_group,
                                                            const std::string& wire_tag,
                                                            const PartitionSpec& partition,
                                                            const SliceSpec& slice) {
    const auto fail = [](const char* message) {
        return ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, message);
    };
    if (!local_group || !local_group->spec || partition.count != 1 || slice.count != 1) {
        return fail("invalid split LINEAR checkpoint route");
    }

    const auto layout = local_group->policy.linear_state_layout;
    if (isSplitLinearState(layout)) {
        // The converter has already provided the whole local conv or SSM buffer.
        try {
            if (linearStateCacheWireTag(layout, local_group->tag) == wire_tag) {
                return ErrorInfo::OkStatus();
            }
        } catch (const std::invalid_argument& error) {
            return fail(error.what());
        }
        return fail("split LINEAR checkpoint wire tag does not match local storage");
    }

    const auto& spec = local_group->spec;
    if (layout != LinearStateLayout::SPLIT_EXPORT || spec->type != KVCacheSpecType::LinearAttention
        || (wire_tag != "linear.conv" && wire_tag != "linear.ssm")) {
        return fail("invalid split LINEAR checkpoint route");
    }
    const bool conv = wire_tag == "linear.conv";
    const size_t offset = conv ? spec->k_block_size_bytes() : 0;
    const size_t bytes = conv ? spec->v_block_size_bytes() : spec->k_block_size_bytes();
    for (auto& [key, info] : blocks) {
        if (info->blocks.size() != 1 || !bytes || offset > info->blocks[0].size_bytes
            || bytes > info->blocks[0].size_bytes - offset) {
            return fail("packed LINEAR checkpoint has incompatible byte geometry");
        }
        auto sliced = std::make_shared<transfer::KeyBlockInfo>(*info);
        sliced->blocks[0].addr = static_cast<char*>(sliced->blocks[0].addr) + offset;
        sliced->blocks[0].size_bytes = bytes;
        info = std::move(sliced);
    }
    return ErrorInfo::OkStatus();
}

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
std::map<size_t, size_t> stateProjection(const GroupBase& group, size_t key_count, size_t key_tokens) {
    if (key_tokens == 0 || group.seqSizePerBlock() == 0 || group.seqSizePerBlock() % key_tokens != 0) {
        throw std::invalid_argument("invalid group/cache-key token stride");
    }
    const auto state = group.policy.linear_state_layout;
    if (state == LinearStateLayout::DOUBLE_BUFFER_SSM || state == LinearStateLayout::SINGLE_SSM) {
        if (key_count == 0) {
            return {};
        }
        // Bank 0 owns the committed handoff state even with a long cached prefix.
        return {{key_count - 1, 0}};
    }
    const size_t             span  = group.seqSizePerBlock() / key_tokens;
    const size_t             slots = key_count / span + (key_count % span != 0);
    std::map<size_t, size_t> result;
    // The group span already incorporates CP scaling. Do not compact it again.
    for (const auto& pair : buildCacheStorePlan(group.policy, slots, 0, true, 0, 1, span, key_count)) {
        result.emplace(static_cast<size_t>(pair.key_index), static_cast<size_t>(pair.offset_index));
    }
    return result;
}
}  // namespace

ErrorResult<std::vector<std::shared_ptr<LayerCacheBuffer>>>
LayerCacheBufferUtil::convert(KVCacheResource&     resource,
                              const CacheTopology& topology,
                              int                  start_block_idx,
                              int                  block_count,
                              int                  cp_rank,
                              int                  cp_size,
                              size_t               cache_key_tokens_per_block) {
    std::vector<std::shared_ptr<LayerCacheBuffer>> result;
    for (const auto& layer : topology.layers()) {
        auto buffers = convertLayer(resource,
                                    topology,
                                    layer.layer_id,
                                    start_block_idx,
                                    block_count,
                                    cp_rank,
                                    cp_size,
                                    cache_key_tokens_per_block);
        if (!buffers.ok()) {
            return buffers.status();
        }
        for (auto& buffer : buffers.value()) {
            result.push_back(std::move(buffer));
        }
    }
    return std::move(result);
}

ErrorResult<std::vector<std::shared_ptr<LayerCacheBuffer>>>
LayerCacheBufferUtil::convertLayer(KVCacheResource&     resource,
                                   const CacheTopology& topology,
                                   int                  layer_id,
                                   int                  start_block_idx,
                                   int                  block_count,
                                   int                  cp_rank,
                                   int                  cp_size,
                                   size_t               cache_key_tokens_per_block) {
    std::vector<std::shared_ptr<LayerCacheBuffer>> result;
    if (layer_id < 0 || static_cast<size_t>(layer_id) >= topology.layers().size()) {
        return conversionError("layer=" + std::to_string(layer_id) + ": invalid layer");
    }
    for (const auto& group : topology.groupsForLayer(layer_id)) {
        auto buffer = convertLayerTag(resource,
                                      group.get(),
                                      layer_id,
                                      start_block_idx,
                                      block_count,
                                      cp_rank,
                                      cp_size,
                                      cache_key_tokens_per_block);
        if (!buffer.ok()) {
            return buffer.status();
        }
        if (buffer.value()) {
            result.push_back(std::move(buffer.value()));
        }
    }
    return std::move(result);
}

ErrorResult<std::shared_ptr<LayerCacheBuffer>>
LayerCacheBufferUtil::convertLayerTag(KVCacheResource& resource,
                                      const GroupBase& group,
                                      int              layer_id,
                                      int              start_block_idx,
                                      int              block_count,
                                      int              cp_rank,
                                      int              cp_size,
                                      size_t           cache_key_tokens_per_block) {
    const size_t      count   = resource.cacheKeys().size();
    const std::string context = "layer=" + std::to_string(layer_id) + " tag=" + group.tag;
    if (cp_size <= 0 || cp_rank < 0 || cp_rank >= cp_size || start_block_idx < 0 || block_count < -1
        || static_cast<size_t>(start_block_idx) > count) {
        return conversionError(context + ": invalid range or CP rank/size");
    }
    size_t begin = static_cast<size_t>(start_block_idx);
    if (block_count > 0 && static_cast<size_t>(block_count) > count - begin) {
        return conversionError(context + ": requested block range exceeds cache keys");
    }
    const size_t end = block_count >= 0 ? begin + static_cast<size_t>(block_count) : count;
    std::vector<size_t> positions;
    if (group.policy.group_type != CacheGroupType::FULL) {
        try {
            for (const auto& [pos, slot] : stateProjection(group, count, cache_key_tokens_per_block)) {
                (void)slot;
                if (pos >= begin && pos < end) {
                    positions.push_back(pos);
                }
            }
        } catch (const std::exception& error) {
            return conversionError(context + ": " + error.what());
        }
    } else {
        if (group.policy.active_tail_blocks > 0) {
            const size_t tail = static_cast<size_t>(group.policy.active_tail_blocks);
            begin             = std::max(begin, end > tail ? end - tail : 0);
        }
        for (size_t pos = begin; pos < end; ++pos) {
            if (CPSlotMapper::physicalBlockPosition(group.policy, pos, count, cp_rank, cp_size)) {
                positions.push_back(pos);
            }
        }
    }
    try {
        const auto& blocks = resource.blocksForLayer(layer_id, group.tag);
        const bool state_group = group.policy.group_type != CacheGroupType::FULL;
        const auto state_slots = state_group ? stateProjection(group, count, cache_key_tokens_per_block) :
                                               std::map<size_t, size_t>{};
        std::vector<size_t> available;
        for (size_t pos : positions) {
            std::optional<size_t> physical;
            if (state_group) {
                const auto it = state_slots.find(pos);
                if (it != state_slots.end()) {
                    physical = it->second;
                }
            } else {
                physical = CPSlotMapper::physicalBlockPosition(group.policy, pos, count, cp_rank, cp_size);
            }
            if (!physical || *physical >= blocks.size()) {
                return conversionError(context + ": physical block position out of range");
            }
            // Inventory publishes only available blocks; required routes remain strict below.
            if (!isNullBlockIdx(blocks[*physical])) {
                available.push_back(pos);
            }
        }
        return convertLayerTagForRoute(
            resource, group, layer_id, available, cp_rank, cp_size, cache_key_tokens_per_block);
    } catch (const std::exception& error) {
        return conversionError(context + ": " + error.what());
    }
}

ErrorResult<std::shared_ptr<LayerCacheBuffer>>
LayerCacheBufferUtil::convertLayerTagForRoute(KVCacheResource&           resource,
                                              const GroupBase&           group,
                                              int                        layer_id,
                                              const std::vector<size_t>& logical_positions,
                                              int                        cp_rank,
                                              int                        cp_size,
                                              size_t                     cache_key_tokens_per_block,
                                              bool                       shared_pp_block_table) {
    const std::string context = "layer=" + std::to_string(layer_id) + " tag=" + group.tag;
    if (cp_size <= 0 || cp_rank < 0 || cp_rank >= cp_size) {
        return conversionError(context + ": invalid CP rank/size");
    }
    if (logical_positions.empty()) {
        return std::shared_ptr<LayerCacheBuffer>{};
    }
    try {
        const auto& keys   = resource.cacheKeys();
        // The PP scheduler has already checked target-layer ownership. The
        // shared allocation is keyed by tag in the Stage 0 resource.
        const auto& blocks =
            shared_pp_block_table ? resource.blocks(group.tag) : resource.blocksForLayer(layer_id, group.tag);
        auto        buffer = std::make_shared<LayerCacheBuffer>(layer_id, group.tag);
        const bool  state_group = group.policy.group_type != CacheGroupType::FULL;
        const auto  state_slots =
            state_group ? stateProjection(group, keys.size(), cache_key_tokens_per_block) : std::map<size_t, size_t>{};
        // Resolve every requested key exactly; an inactive/missing slot is an error, never a silent skip.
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
                physical = CPSlotMapper::physicalBlockPosition(group.policy, pos, keys.size(), cp_rank, cp_size);
            }
            const std::string key_context = pos_context + " cache_key=" + std::to_string(keys[pos]);
            if (!physical || *physical >= blocks.size()) {
                return conversionError(key_context + " block_id=<missing> physical_pos="
                                       + (physical ? std::to_string(*physical) : "<missing>")
                                       + " key_tokens=" + std::to_string(cache_key_tokens_per_block)
                                       + " group_tokens=" + std::to_string(group.seqSizePerBlock())
                                       + ": required physical block is missing");
            }
            if (isNullBlockIdx(blocks[*physical]) || blocks[*physical] < 0) {
                return conversionError(key_context + " block_id=" + std::to_string(blocks[*physical])
                                       + " physical_pos=" + std::to_string(*physical)
                                       + " key_tokens=" + std::to_string(cache_key_tokens_per_block) + " group_tokens="
                                       + std::to_string(group.seqSizePerBlock()) + ": null/invalid block");
            }
            if (buffer->blockIdMap().count(keys[pos])) {
                return conversionError(bufferContext(*buffer, keys[pos], blocks[*physical]) + ": duplicate cache key");
            }
            buffer->addBlockId(keys[pos], blocks[*physical]);
        }
        if (buffer->blockIdMap().size() != logical_positions.size()) {
            return conversionError(context + ": incomplete route key set");
        }
        return std::move(buffer);
    } catch (const std::exception& error) {
        return conversionError(context + ": " + error.what());
    }
}

ErrorResult<std::vector<std::shared_ptr<LayerCacheBuffer>>>
LayerCacheBufferUtil::convertTagForRoute(KVCacheResource&           resource,
                                         const CacheTopology&       topology,
                                         const std::string&         cache_tag,
                                         const std::vector<size_t>& positions,
                                         int                        cp_rank,
                                         int                        cp_size,
                                         size_t                     cache_key_tokens_per_block,
                                         int                        layer_end) {
    std::vector<std::shared_ptr<LayerCacheBuffer>> result;
    if (positions.empty()) {
        return std::move(result);
    }
    const auto group = std::find_if(
        topology.groups().begin(), topology.groups().end(), [&](const auto& entry) { return entry.tag == cache_tag; });
    if (group == topology.groups().end() || topology.layerIdsForGroup(cache_tag).empty()) {
        return conversionError("tag=" + cache_tag + ": non-empty route has no topology layers");
    }
    for (int layer_id : topology.layerIdsForGroup(cache_tag)) {
        if (layer_id >= layer_end) {
            continue;
        }
        auto buffer = convertLayerTagForRoute(
            resource, *group, layer_id, positions, cp_rank, cp_size, cache_key_tokens_per_block);
        if (!buffer.ok()) {
            return buffer.status();
        }
        result.push_back(std::move(buffer.value()));
    }
    return std::move(result);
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
