#pragma once

#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rtp_llm {

// Only draft-window peers need to agree on this protocol revision.
inline constexpr uint32_t kM3ProDSparkWindowProtocolVersion = 1;

/// @brief head 维切分参数，直接喂给 LayerBlockConverter::convertIndexToBuffer。
struct PartitionSpec {
    int count = 1;
    int id    = 0;

    bool operator==(const PartitionSpec& o) const {
        return count == o.count && id == o.id;
    }
    bool operator!=(const PartitionSpec& o) const {
        return !(*this == o);
    }
};

/// @brief CP 字节切分参数，直接喂给 CPSlotMapper::sliceBlockForPeer。
/// 只施加在「持整块」的那一侧，且用对端的 CP 几何（设计文档 Step 4）。
struct SliceSpec {
    CpBlockSliceMode mode  = CpBlockSliceMode::NONE;
    int              count = 1;
    int              index = 0;

    bool operator==(const SliceSpec& o) const {
        return mode == o.mode && count == o.count && index == o.index;
    }
    bool operator!=(const SliceSpec& o) const {
        return !(*this == o);
    }
};

/// @brief 键选择规则：一个「模 lcm(src.cpSize, dst.cpSize) 的剩余类」，外加 COMPACT 的尾键例外。
///
/// 不能用 (cp_size, cp_rank) 表达 —— 两侧都分片且 dst 更细时，需要的是两个剩余类的交集，
/// 由中国剩余定理它是模 lcm 的剩余类。参见设计文档 Step 3 与用例 A11。
struct KeyShardSpec {
    int  modulus           = 1;
    int  residue           = 0;
    bool include_final_key = false;

    /// 只保留解析结果里最后 tail_count 个位置；0 表示不限制。
    ///
    /// 来源是 CacheGroupPolicy::active_tail_blocks（LINEAR=1、SWA=2、FULL=0）。**必须由编排层
    /// 折进规则、不能让两侧各自筛**：`buildCacheStorePlan` 的 `start = total - tail_count` 里的
    /// `total` 必须是 group 的物理块数。P/D 使用相同的 group token 跨度和基础 key 粒度，
    /// 不以本端传输 CP 数解释 key 下标。
    int tail_count = 0;

    // 副本均分（设计文档 Step 3b，默认关闭）：在剩余类之上再筛一层。
    int replica_split_count = 1;
    int replica_split_index = 0;

    // A private draft pool reads the logical suffix before applying CP ownership.
    // Decode target-prefix reuse cannot satisfy this independent suffix.
    size_t logical_tail_count = 0;

    bool operator==(const KeyShardSpec& o) const {
        return modulus == o.modulus && residue == o.residue && include_final_key == o.include_final_key
               && tail_count == o.tail_count && replica_split_count == o.replica_split_count
               && replica_split_index == o.replica_split_index && logical_tail_count == o.logical_tail_count;
    }
    bool operator!=(const KeyShardSpec& o) const {
        return !(*this == o);
    }
};

/// @brief 一条传输路径 = 一个 (src_rank, dst_rank, cache_tag) 组合。
///
/// TP planning leaves layers empty. PP planning attaches the exact layers
/// that share this route's key rule and shard geometry.
struct TransferRoute {
    struct LayerMapping {
        int global_id;
        int src_local_id;
        int dst_local_id;
    };

    int         route_id = 0;
    int         src_rank = 0;  // prefill worker index
    int         dst_rank = 0;  // decode worker index
    std::string cache_tag;

    KeyShardSpec  src_keys;
    PartitionSpec src_partition;
    PartitionSpec dst_partition;
    SliceSpec     src_slice;
    SliceSpec     dst_slice;

    // Step 5 的形状校验留痕，便于断言与排障。
    size_t src_bytes = 0;
    size_t dst_bytes = 0;
    size_t cache_key_tokens_per_block = 0;
    size_t group_tokens_per_block     = 0;
    std::vector<LayerMapping> layers                     = {};
    size_t                    src_slice_payload_bytes    = 0;
    size_t                    dst_slice_payload_bytes    = 0;
    bool                      linear_qkv_segments        = false;
    bool                      filter_prefill_keys        = false;
};

struct TransferPlan {
    std::vector<TransferRoute> routes;
    uint64_t                   layout_digest = 0;

    std::vector<const TransferRoute*> forDecodeRank(int dst_rank) const {
        std::vector<const TransferRoute*> out;
        for (const auto& r : routes) {
            if (r.dst_rank == dst_rank) {
                out.push_back(&r);
            }
        }
        return out;
    }

    std::vector<const TransferRoute*> forPrefillRank(int src_rank) const {
        std::vector<const TransferRoute*> out;
        for (const auto& r : routes) {
            if (r.src_rank == src_rank) {
                out.push_back(&r);
            }
        }
        return out;
    }

    std::vector<const TransferRoute*> forTag(const std::string& tag) const {
        std::vector<const TransferRoute*> out;
        for (const auto& r : routes) {
            if (r.cache_tag == tag) {
                out.push_back(&r);
            }
        }
        return out;
    }

    std::vector<const TransferRoute*> forDecodeRankAndTag(int dst_rank, const std::string& tag) const {
        std::vector<const TransferRoute*> out;
        for (const auto& r : routes) {
            if (r.dst_rank == dst_rank && r.cache_tag == tag) {
                out.push_back(&r);
            }
        }
        return out;
    }

    /// 稳定的 route 摘要，通过 StartLoad 传递，在资源等待和传输派发前校验两侧计划。
    uint64_t digest() const;
};

struct PlanResult {
    TransferPlan plan;
    ErrorInfo    error;

    bool ok() const {
        return error.ok();
    }
};

}  // namespace rtp_llm
