#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/BackingLayout.h"

namespace rtp_llm {

struct CacheConfig;
struct KVCacheConfig;

bool          buildBlockTreeGroupMembers(const CacheConfig& config, std::vector<std::vector<std::string>>& members);
BackingLayout computeBlockTreeBackingLayout(const CacheConfig&              config,
                                            const std::vector<std::string>& members,
                                            bool                            enable_crc,
                                            size_t                          alignment);

struct BlockTreeCrcWorkspacePlan {
    size_t batch_size{0};
    size_t slots_per_loop{kDefaultCrcSlotsPerWorkLoop};
    size_t device_bytes{0};
};

// Prefer the configured batch size and reduce concurrency first. The soft
// budget may be exceeded by a single-item slot per worker and direction.
BlockTreeCrcWorkspacePlan
planBlockTreeCrcWorkspaces(const CacheConfig& config, const KVCacheConfig& options, size_t budget_bytes);

// Shared by pre-allocation budgeting and WorkLoop construction.
size_t crcTransferWorkspaceCount(size_t workers, size_t slots_per_loop);
// Explicit GPU allocations for this rank's CRC services. No pools or CUDA
// resources are created, and no capacity-dependent KV allocations are counted.
size_t blockTreeTransferDeviceMemory(const CacheConfig& config, const KVCacheConfig& options);

}  // namespace rtp_llm
