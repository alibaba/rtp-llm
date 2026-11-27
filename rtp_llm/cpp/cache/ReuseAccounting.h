#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rtp_llm {

struct ReuseAccounting {
    struct Match {
        size_t  index;
        int64_t publication_version;
    };
    std::vector<Match> unaccounted_blocks;

    size_t unaccountedBlocks(size_t reused_blocks) const {
        auto end = std::lower_bound(unaccounted_blocks.begin(), unaccounted_blocks.end(), reused_blocks,
                                    [](const Match& match, size_t limit) { return match.index < limit; });
        return end - unaccounted_blocks.begin();
    }
};

}  // namespace rtp_llm
