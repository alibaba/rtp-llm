#pragma once

#include <string>
#include <string_view>

namespace rtp_llm {
// Builds without a trusted image source retain the URL-based cache identity.
inline std::string imageSourceIdentity(std::string_view) {
    return {};
}
}  // namespace rtp_llm
