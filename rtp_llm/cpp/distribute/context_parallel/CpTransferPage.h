#pragma once

#include <cstddef>
#include <optional>
#include <vector>
#include "rtp_llm/cpp/cache/CacheGroupType.h"

namespace rtp_llm {

// Describes one physical rank's table in global cache-key coordinates.
struct CpTransferPage {
    CacheGroupType     type        = CacheGroupType::FULL;
    CpBlockMappingMode mapping     = CpBlockMappingMode::NONE;
    size_t             tail_blocks = 0;
    size_t             key_span    = 1;
    int                rank        = 0;
    int                width       = 1;

    static CpTransferPage
        forEndpoint(CacheGroupPolicy policy, size_t group_tokens, size_t key_tokens, int rank, int width);
    int roundRobinOwner(size_t position) const {
        return static_cast<int>(position % width);
    }
    size_t roundRobinLocalCount(size_t key_count) const {
        const auto first = static_cast<size_t>(rank);
        return key_count <= first ? 0 : 1 + (key_count - 1 - first) / width;
    }
    size_t roundRobinPosition(size_t local_slot) const {
        return local_slot * width + rank;
    }
    std::vector<size_t>   inventoryPositions(size_t begin, size_t end, size_t key_count) const;
    std::optional<size_t> slot(size_t position, size_t key_count) const;
    bool                  isActiveStateSlot(size_t slot, size_t key_count) const;
};

struct CpTransferSlice {
    CpBlockSliceMode mode  = CpBlockSliceMode::NONE;
    int              count = 1;
    int              index = 0;

    size_t byteExtent(size_t stride, size_t payload) const {
        return mode == CpBlockSliceMode::PAYLOAD_BYTES && count > 1 ? payload : stride;
    }

    struct ByteRange {
        size_t offset;
        size_t size;
    };

    bool valid() const {
        return count > 0 && index >= 0 && index < count
               && (mode == CpBlockSliceMode::EQUAL_BYTES || mode == CpBlockSliceMode::PAYLOAD_BYTES
                   || (mode == CpBlockSliceMode::NONE && count == 1));
    }

    // The sliceable region must fit the physical block and tile exactly across its peers.
    std::optional<ByteRange> physicalRange(size_t stride, size_t payload) const {
        if (!valid()) {
            return std::nullopt;
        }
        const size_t extent = byteExtent(stride, payload);
        if (extent == 0 || extent > stride || extent % static_cast<size_t>(count) != 0) {
            return std::nullopt;
        }
        const size_t bytes = extent / static_cast<size_t>(count);
        return ByteRange{bytes * static_cast<size_t>(index), bytes};
    }

    bool operator==(const CpTransferSlice& other) const {
        return mode == other.mode && count == other.count && index == other.index;
    }
    bool operator!=(const CpTransferSlice& other) const {
        return !(*this == other);
    }
};

}  // namespace rtp_llm
