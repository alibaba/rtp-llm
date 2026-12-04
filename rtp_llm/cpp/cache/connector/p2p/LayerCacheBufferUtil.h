#pragma once

#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/cache/connector/p2p/LayerCacheBuffer.h"
#include "rtp_llm/cpp/cache/connector/p2p/LayerBlockConverter.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/TransferPlan.h"
#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/Types.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include <map>
#include <vector>
#include <memory>

namespace rtp_llm {


/// @brief LayerCacheBuffer 转换工具类
/// 提供 KVCacheResource 到 LayerCacheBuffer 的转换功能
class LayerCacheBufferUtil {
public:
    /// @brief 将 LayerCacheBuffer 转换为 transfer 层需要的 KeyBlockInfoMap
    [[nodiscard]] static ErrorResult<transfer::KeyBlockInfoMap>
    buildKeyBlockInfos(const std::shared_ptr<LayerBlockConverter>& converter,
                       const std::shared_ptr<LayerCacheBuffer>&    layer_cache_buffer,
                       int                                         partition_count = 1,
                       int                                         partition_id    = 0);

    // Repartition LINEAR state and each Q/K/V history row into matching subspans.
    [[nodiscard]] static ErrorResult<transfer::KeyBlockInfoMap>
    buildKeyBlockInfosLinearQkv(const std::shared_ptr<LayerBlockConverter>& converter,
                                const std::shared_ptr<LayerCacheBuffer>&    layer_cache_buffer,
                                const PartitionSpec&                        partition,
                                const KVCacheSpec*                          spec);

    /// @brief 带 CP 字节切分的版本。
    ///   EQUAL_BYTES   -> 切分 block.size_bytes（整个 stride）
    ///   PAYLOAD_BYTES -> 切分 k_block_payload_bytes，只覆盖 payload 区间，
    ///                    stride 的对齐填充尾部不参与传输
    /// 且要求被切的 block 只有一个子块，
    /// 即与 head 维切分互斥 —— planner 的 Step 1 已保证这一点。
    [[nodiscard]] static ErrorResult<transfer::KeyBlockInfoMap>
    buildKeyBlockInfosSliced(const std::shared_ptr<LayerBlockConverter>& converter,
                             const std::shared_ptr<LayerCacheBuffer>&    layer_cache_buffer,
                             int                                         partition_count,
                             int                                         partition_id,
                             const SliceSpec&                            slice,
                             size_t                                      k_block_payload_bytes);

    [[nodiscard]] static ErrorResult<std::map<int64_t, int>>
    projectGroupRouteBlocks(const KVCacheResource&     resource,
                            const GroupBase&           group,
                            const std::vector<size_t>& positions,
                            int                        cp_rank,
                            int                        cp_size,
                            size_t                     cache_key_tokens_per_block);

    // Stage 0 owns the shared allocation by tag. Target layer placement belongs to the PP route.
    [[nodiscard]] static ErrorResult<std::map<int64_t, int>>
    projectPipelineRouteBlocks(const KVCacheResource& resource,
                               const TransferRoute& route,
                               const std::vector<size_t>& positions);
};

}  // namespace rtp_llm
