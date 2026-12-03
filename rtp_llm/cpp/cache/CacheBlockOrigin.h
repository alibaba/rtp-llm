#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace rtp_llm {

enum class CacheBlockOrigin : uint8_t { Unknown = 0, Prefill = 1, Decode = 2 };

// The final producer of a complete canonical block owns its attribution.
inline CacheBlockOrigin blockComputeOrigin(size_t block_index, size_t block_tokens, int64_t prefill_end) {
    if (prefill_end < 0 || block_tokens == 0) {
        return CacheBlockOrigin::Unknown;
    }
    return block_index < static_cast<uint64_t>(prefill_end) / block_tokens ?
               CacheBlockOrigin::Prefill : CacheBlockOrigin::Decode;
}

struct BlockOriginTokenCounts {
    int64_t prefill{0};
    int64_t decode{0};
    int64_t unknown{0};
};

inline BlockOriginTokenCounts countBlockOrigins(const std::vector<CacheBlockOrigin>& origins,
                                               int block_tokens, int64_t adopted_tokens) {
    BlockOriginTokenCounts counts{0, 0, std::max<int64_t>(adopted_tokens, 0)};
    if (block_tokens <= 0 || adopted_tokens <= 0) {
        return counts;
    }
    const size_t adopted_blocks = static_cast<size_t>(adopted_tokens / block_tokens);
    for (size_t i = 0; i < std::min(adopted_blocks, origins.size()); ++i) {
        if (origins[i] == CacheBlockOrigin::Prefill) {
            counts.prefill += block_tokens;
        } else if (origins[i] == CacheBlockOrigin::Decode) {
            counts.decode += block_tokens;
        }
    }
    counts.unknown -= counts.prefill + counts.decode;
    return counts;
}
// Absolute token positions allow different P, D and KVCM block sizes.
struct CacheReuseOriginPrefix {
    int64_t reused_tokens{0};
    int32_t block_tokens{0};
    std::string origins; // One CacheBlockOrigin byte per complete adopted block. Missing bytes are unknown.

    CacheBlockOrigin project(uint64_t begin, uint64_t end) const {
        if (block_tokens <= 0 || end <= begin || begin % block_tokens || end % block_tokens ||
            end / block_tokens > origins.size()) return CacheBlockOrigin::Unknown;
        const size_t first = begin / block_tokens;
        const char origin = origins[first];
        if (origin != static_cast<char>(CacheBlockOrigin::Prefill) && origin != static_cast<char>(CacheBlockOrigin::Decode))
            return CacheBlockOrigin::Unknown;
        for (size_t i = first + 1; i < end / block_tokens; ++i) {
            if (origins[i] != origin) return CacheBlockOrigin::Unknown;
        }
        return static_cast<CacheBlockOrigin>(origin);
    }
};

struct CacheHandoffOrigins {
    int64_t prefill_end{0};
    std::optional<CacheReuseOriginPrefix> prefill;
    CacheReuseOriginPrefix decode;

    CacheBlockOrigin origin(size_t index, size_t stride) const {
        if (!stride || index >= std::numeric_limits<size_t>::max() / stride || prefill_end < 0)
            return CacheBlockOrigin::Unknown;
        const uint64_t begin = index * stride, end = begin + stride;
        const uint64_t local = std::max<int64_t>(0, decode.reused_tokens);
        if (end <= local) return decode.project(begin, end);
        if (end > static_cast<uint64_t>(prefill_end)) return CacheBlockOrigin::Decode;
        if (!prefill) return CacheBlockOrigin::Unknown;
        if (end > static_cast<uint64_t>(prefill->reused_tokens)) return CacheBlockOrigin::Prefill;
        const auto source = prefill->project(std::max(local, begin), end);
        return begin < local && decode.project(begin, local) != source ? CacheBlockOrigin::Unknown : source;
    }
};
}  // namespace rtp_llm
