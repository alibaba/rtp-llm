#pragma once

#include <string>
#include <vector>
#include "rtp_llm/cpp/cache/CacheBlockOrigin.h"

namespace rtp_llm::kvcm {

// Single-byte producer tags. Older or unrecognized payloads have unknown origin.
inline constexpr char kPrefillMeta[] = "P";
inline constexpr char kDecodeMeta[] = "D";

inline std::vector<std::string> encodeCacheKeyMetas(const std::vector<CacheBlockOrigin>& origins, size_t count) {
    if (count > origins.size()) return {};
    std::vector<std::string> result(count);
    for (size_t i = 0; i < count; ++i) {
        if (origins[i] == CacheBlockOrigin::Prefill) result[i] = kPrefillMeta;
        if (origins[i] == CacheBlockOrigin::Decode) result[i] = kDecodeMeta;
    }
    return result;
}

inline std::vector<CacheBlockOrigin> decodeCacheKeyMetas(const std::vector<std::string>& metas, size_t begin, size_t count) {
    if (begin > metas.size() || count > metas.size() - begin) return {};
    std::vector<CacheBlockOrigin> origins(count, CacheBlockOrigin::Unknown);
    for (size_t i = 0; i < count; ++i) {
        const auto& wire = metas[begin + i];
        if (wire == kPrefillMeta) origins[i] = CacheBlockOrigin::Prefill;
        if (wire == kDecodeMeta) origins[i] = CacheBlockOrigin::Decode;
    }
    return origins;
}

}  // namespace rtp_llm::kvcm
