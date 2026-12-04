#include "rtp_llm/cpp/cache/FullCacheManager.h"

#include <algorithm>
#include <utility>

#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace {

int missingFullBlocks(const BlockIds& block_ids, int total_slots, std::vector<size_t>* holes = nullptr) {
    const auto&  blocks  = block_ids.blocks();
    const size_t limit   = std::min(blocks.size(), static_cast<size_t>(total_slots));
    int          missing = total_slots - static_cast<int>(limit);
    for (size_t i = 0; i < limit; ++i) {
        if (isNullBlockIdx(blocks[i])) {
            ++missing;
            if (holes != nullptr) {
                holes->push_back(i);
            }
        }
    }
    return missing;
}

}  // namespace

int FullCacheManager::needBlocksNum(int seq_len, int current_blocks, int reserve_step) const {
    const int block_size = seqSizePerBlock();
    return std::max((seq_len + reserve_step + block_size - 1) / block_size - current_blocks, 0);
}

int FullCacheManager::estimatePeakNeedBlocks(int                     seq_len,
                                             const BlockIndicesType& current_block_indices,
                                             int                     remaining_tokens,
                                             int                     reserve_step,
                                             bool                    enable_reuse_cache,
                                             bool /*reclaim_history*/,
                                             int /*extra_tail_blocks*/) const {
    (void)enable_reuse_cache;
    const int current_blocks = static_cast<int>(current_block_indices.size());
    return std::max(
        (seq_len + remaining_tokens + reserve_step + seqSizePerBlock() - 1) / seqSizePerBlock() - current_blocks, 0);
}

int FullCacheManager::estimateInitialBatchPeakNeedBlocks(int  seq_len,
                                                         int  common_seq_len,
                                                         int  remaining_tokens,
                                                         int  reserve_step,
                                                         bool enable_reuse_cache,
                                                         int  target_batch_size,
                                                         bool /*reclaim_history*/,
                                                         int /*extra_tail_blocks*/) const {
    (void)enable_reuse_cache;
    const int batch_size    = std::max(target_batch_size, 1);
    const int common_blocks = (common_seq_len + seqSizePerBlock() - 1) / seqSizePerBlock();
    const int peak_blocks   = (seq_len + remaining_tokens + reserve_step + seqSizePerBlock() - 1) / seqSizePerBlock();
    return common_blocks + batch_size * std::max(peak_blocks - common_blocks, 0);
}

NeedBlocksInfo FullCacheManager::getNeedBlocks(int                      common_seq_len,
                                               int                      seq_len,
                                               int                      reserve_step,
                                               int                      reuse_blocks_len,
                                               bool                     reuse_enabled,
                                               const RequiredPositions& required_positions,
                                               size_t /*reclaimed_prefix_blocks*/) const {
    NeedBlocksInfo info;
    const int      common_slots        = needBlocksNum(common_seq_len, /*current_blocks=*/0);
    const int      total_slots         = needBlocksNum(seq_len, /*current_blocks=*/0, reserve_step);
    const int      reused_common_slots = reuse_enabled ? std::min(std::max(reuse_blocks_len, 0), common_slots) : 0;
    info.common_blocks                 = std::max(common_slots - reused_common_slots, 0);
    info.extra_blocks                  = std::max(total_slots - common_slots, 0);
    if (reuse_enabled) {
        for (const size_t position : required_positions) {
            if (position < static_cast<size_t>(reused_common_slots)) {
                ++info.common_blocks;
            }
        }
    }
    return info;
}

int FullCacheManager::incrMallocNeedBlocks(const BlockIds&          block_ids,
                                           int                      seq_len,
                                           bool                     is_decode,
                                           bool                     enable_reuse_cache,
                                           int                      reserve_step,
                                           const RequiredPositions& required_positions) const {
    (void)is_decode;
    (void)enable_reuse_cache;
    (void)required_positions;
    return missingFullBlocks(block_ids, needBlocksNum(seq_len, 0, reserve_step));
}

bool FullCacheManager::malloc(BlockIds&            block_ids,
                              int                  seq_len,
                              bool                 enable_reuse_cache,
                              int                  reserve_step,
                              std::vector<size_t>* backfilled_positions,
                              const RequiredPositions& /*required_positions*/) {
    if (backfilled_positions != nullptr) {
        backfilled_positions->clear();
    }
    (void)enable_reuse_cache;
    std::vector<size_t> positions_to_backfill;
    const int need_blocks_num =
        missingFullBlocks(block_ids, needBlocksNum(seq_len, 0, reserve_step), &positions_to_backfill);
    const int new_slots = need_blocks_num - static_cast<int>(positions_to_backfill.size());
    if (need_blocks_num == 0) {
        return true;
    }
    auto free_blocks_num = freeBlocksNum();
    if (free_blocks_num < need_blocks_num) {
        if (!ensureFreeBlocks(need_blocks_num)) {
            RTP_LLM_LOG_WARNING(
                "Insufficient free blocks for common part: need %d, have %zu", need_blocks_num, free_blocks_num);
            return false;
        }
    }

    auto result = block_pool_->malloc(static_cast<size_t>(need_blocks_num));
    if (!result.has_value() || result->size() != static_cast<size_t>(need_blocks_num)) {
        return false;
    }
    block_pool_->incRef(*result);

    size_t allocated_index = 0;
    for (const size_t position : positions_to_backfill) {
        block_ids.setAt(position, (*result)[allocated_index++]);
    }
    if (backfilled_positions != nullptr) {
        *backfilled_positions = std::move(positions_to_backfill);
    }

    BlockIndicesType new_blocks;
    new_blocks.reserve(static_cast<size_t>(new_slots));
    for (int i = 0; i < new_slots; ++i) {
        new_blocks.push_back((*result)[allocated_index++]);
    }
    if (!new_blocks.empty()) {
        block_ids.add(new_blocks);
    }
    RTP_LLM_CHECK_WITH_INFO(allocated_index == result->size(),
                            "full kv allocation accounting mismatch, used=%zu allocated=%zu",
                            allocated_index,
                            result->size());
    return true;
}

void FullCacheManager::removeSkippedBlocks(BlockIds& /*block_ids*/,
                                           bool /*enable_reuse_cache*/,
                                           int /*reserve_step*/,
                                           int /*extra_tail_blocks*/) {}

}  // namespace rtp_llm
