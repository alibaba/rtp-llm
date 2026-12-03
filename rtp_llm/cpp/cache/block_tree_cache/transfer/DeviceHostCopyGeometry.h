#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"

namespace rtp_llm {

/** A PP stage may own none of the layers in a GroupSet. */
inline int getLocalDeviceIndex(const GroupSet& group) {
    for (const auto& pool : group.devicePools()) {
        if (pool && pool->config().allocate_storage) {
            return pool->deviceIndex();
        }
    }
    return -1;
}

inline bool isPlainDeviceTransferGroup(const GroupSet& group) {
    const auto& pools = group.devicePools();
    if (group.crcEnabled() || group.storageBytes() != group.payloadBytes()) {
        return false;
    }
#if USING_CUDA || USING_ROCM
    const int device = getLocalDeviceIndex(group);
    return device >= 0 && std::all_of(pools.begin(), pools.end(), [device](const auto& pool) {
        return pool && (!pool->config().allocate_storage || pool->deviceIndex() == device);
    });
#else
    bool has_backed_pool = false;
    for (const auto& pool : pools) {
        if (!pool) {
            return false;
        }
        if (pool->config().allocate_storage) {
            if (pool->config().use_pinned_cpu_backing || pool->deviceIndex() != -1) {
                return false;
            }
            has_backed_pool = true;
        }
    }
    return has_backed_pool;
#endif
}

// Describes one contiguous slice of a backing without owning its device memory.
// buffer contains the device address and the number of payload bytes to copy.
// host_offset is the byte offset of this slice within the host payload.
// member_group_id is the index of the member group within the GroupSet.
// local_layer_index is the layer ordinal within that member's device pool.
struct DeviceHostCopyTileGeometry {
    BlockInfo buffer;
    size_t    host_offset;
    size_t    member_group_id;
    size_t    local_layer_index;
};

// Enumerate one backing before copy plans are merged by device. Production
// GroupSets use the pool's per-layer physical geometry, including MTP layers
// whose strides differ from the logical tag's spec. GroupSets without an explicit
// physical payload require each buffer to match its logical full-block stride.
inline std::vector<DeviceHostCopyTileGeometry> getDeviceHostCopyTiles(const GroupSet&                  group,
                                                                      const std::vector<BlockIdxType>& blocks) {
    const auto& tags  = group.groupTags();
    const auto& pools = group.devicePools();
    if (tags.empty() || pools.size() != tags.size() || blocks.size() != pools.size()) {
        throw std::invalid_argument("device-host backing tag/pool/block count mismatch");
    }
    size_t                                  offset = 0;
    std::vector<DeviceHostCopyTileGeometry> tiles;
    for (size_t member = 0; member < tags.size(); ++member) {
        if (!pools[member]) {
            throw std::invalid_argument("device-host backing has a null pool");
        }
        const auto& base      = group.group(tags[member]);
        const auto  layer_ids = group.topologyPtr()->layerIdsForGroup(tags[member]);
        if (layer_ids.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("device-host backing layer count overflow");
        }
        for (size_t layer = 0; layer < layer_ids.size(); ++layer) {
            // Device pools use group-local layer ordinals, not model-global IDs.
            const auto buffers = pools[member]->convertIndexToBuffer(static_cast<int>(layer), blocks[member]);
            const auto append  = [&](size_t index, size_t bytes) {
                if (!bytes) {
                    return;
                }
                if (index >= buffers.size() || !buffers[index].addr || buffers[index].size_bytes != bytes
                    || offset > group.payloadBytes() || bytes > group.payloadBytes() - offset) {
                    throw std::invalid_argument("device-host backing tile exceeds its buffer or payload");
                }
                auto buffer       = buffers[index];
                buffer.size_bytes = bytes;
                tiles.push_back({buffer, offset, member, layer});
                offset += bytes;
            };
            if (group.usesPhysicalPayloadGeometry()) {
                for (size_t index = 0; index < buffers.size(); ++index) {
                    append(index, buffers[index].size_bytes);
                }
            } else {
                append(0, base.kvBlockStrideBytes());
                append(1, base.kvScaleStrideBytes());
            }
        }
    }
    if (offset != group.payloadBytes()) {
        throw std::invalid_argument("device-host backing payload geometry mismatch");
    }
    return tiles;
}

}  // namespace rtp_llm
