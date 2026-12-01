#include "rtp_llm/cpp/distribute/context_parallel/CpTransferPage.h"
#include <stdexcept>

namespace rtp_llm {

CpTransferPage
CpTransferPage::forEndpoint(CacheGroupPolicy policy, size_t group_tokens, size_t key_tokens, int rank, int width) {
    if (width <= 0 || rank < 0 || rank >= width) {
        throw std::invalid_argument("invalid CP endpoint rank or width");
    }
    size_t span = 1;
    if (policy.group_type != CacheGroupType::FULL) {
        if (key_tokens == 0 || group_tokens == 0 || group_tokens % key_tokens != 0) {
            throw std::invalid_argument("invalid group/cache-key token stride");
        }
        span = group_tokens / key_tokens;
    }
    return {policy.group_type, policy.cp_mapping, policy.active_tail_blocks, span, rank, width};
}

std::vector<size_t> CpTransferPage::inventoryPositions(size_t begin, size_t end, size_t key_count) const {
    std::vector<size_t> positions;
    if (begin >= end || end > key_count) {
        return positions;
    }
    if (type == CacheGroupType::FULL) {
        if (tail_blocks > 0 && end > tail_blocks) {
            begin = std::max(begin, end - tail_blocks);
        }
        for (size_t pos = begin; pos < end; ++pos) {
            if (slot(pos, key_count)) {
                positions.push_back(pos);
            }
        }
        return positions;
    }
    const size_t last_slot  = (key_count - 1) / key_span;
    size_t       first_slot = begin / key_span;
    if (tail_blocks > 0 && last_slot >= tail_blocks) {
        first_slot = std::max(first_slot, last_slot + 1 - tail_blocks);
    }
    for (size_t i = first_slot; i <= (end - 1) / key_span; ++i) {
        const size_t pos = i == last_slot ? key_count - 1 : (i + 1) * key_span - 1;
        if (pos < end) {
            positions.push_back(pos);
        }
    }
    return positions;
}

std::optional<size_t> CpTransferPage::slot(size_t position, size_t key_count) const {
    if (position >= key_count) {
        return std::nullopt;
    }
    if (type != CacheGroupType::FULL) {
        if (position % key_span != key_span - 1 && position + 1 != key_count) {
            return std::nullopt;
        }
        return position / key_span;
    }
    if (width == 1) {
        return position;
    }
    if (mapping == CpBlockMappingMode::BLOCK_ROUND_ROBIN) {
        return roundRobinOwner(position) == rank ? std::optional<size_t>(position / width) : std::nullopt;
    }
    if (mapping == CpBlockMappingMode::COMPACT_LAST_RANK) {
        if (roundRobinOwner(position) != width - 1 && position + 1 != key_count) {
            return std::nullopt;
        }
        return position / width;
    }
    return position;
}

bool CpTransferPage::isActiveStateSlot(size_t slot, size_t key_count) const {
    if (type == CacheGroupType::FULL || tail_blocks == 0) {
        return true;
    }
    const size_t slots = key_count / key_span + (key_count % key_span != 0);
    return slots <= tail_blocks || slot >= slots - tail_blocks;
}

}  // namespace rtp_llm
