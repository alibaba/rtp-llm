#pragma once

#include <cstdint>
#include <limits>
#include <string>

#include "rtp_llm/cpp/cache/block_tree_cache/evict/TierWatermark.h"

namespace rtp_llm {

// RTP's startup options. BlockTreeCacheFactory validates and converts these
// values when constructing the native cache and its backing pools.
struct RtpBlockTreeCacheConfig {
    bool        enable_memory_cache  = false;
    bool        enable_disk_cache    = false;
    int64_t     memory_cache_size_mb = 0;
    std::string disk_cache_paths;
    int64_t     disk_cache_size_mb    = 0;
    bool        disk_cache_buffered_io = true;
    // Usable HOST SWA blocks per FULL block; does not change checkpoint spacing.
    double memory_cache_swa_block_ratio = 1.0;

    int64_t device_host_timeout_ms                          = 10000;
    int64_t disk_to_device_timeout_ms                       = 3000;
    int64_t host_to_disk_timeout_ms                         = 3000;
    int64_t disk_cache_staging_block_count                  = 128;
    int64_t memory_cache_max_descriptors_per_transfer_batch = 32;
    int64_t block_tree_transfer_worker_count                = 2;
    int64_t block_tree_transfer_queue_max_size              = 10000;
    int     block_tree_task_pool_size                       = 4;
    int64_t block_tree_business_queue_max_size              = 10000;

    std::string device_eviction_policy                          = "lru";
    std::string memory_eviction_policy                          = "lru";
    std::string disk_eviction_policy                            = "lru";
    std::string block_tree_last_tier_evict_strategy              = "on_demand";
    int64_t     device_cache_evict_max_pending_bytes             = 0;
    int64_t     host_cache_evict_max_pending_bytes               = 100 * 1024 * 1024;
    double      block_tree_device_evict_low_watermark_ratio      = kDefaultDeviceLowWatermarkRatio;
    double      block_tree_device_evict_high_watermark_ratio     = kDefaultDeviceHighWatermarkRatio;
    double      block_tree_memory_evict_low_watermark_ratio      = kDefaultMemoryLowWatermarkRatio;
    double      block_tree_memory_evict_high_watermark_ratio     = kDefaultMemoryHighWatermarkRatio;
    double      block_tree_disk_evict_low_watermark_ratio        = kDefaultDiskLowWatermarkRatio;
    double      block_tree_disk_evict_high_watermark_ratio       = kDefaultDiskHighWatermarkRatio;

    int64_t block_tree_frozen_force_release_timeout_ms = 300000;
    // A zero interval disables the FULL prefix scanner.
    int64_t block_tree_full_prefix_scan_interval_ms = 30000;

    bool hasValidFrozenForceReleaseTimeout() const {
        return block_tree_frozen_force_release_timeout_ms >= 0
               && block_tree_frozen_force_release_timeout_ms <= std::numeric_limits<int>::max();
    }
};

}  // namespace rtp_llm
