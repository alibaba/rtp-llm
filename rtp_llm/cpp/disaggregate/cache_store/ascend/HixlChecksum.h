// Copyright (c) 2026 Alibaba Cloud.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace rtp_llm {

inline uint32_t hixlCrc32(const void* data, size_t len) {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> table{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        return table;
    }();
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t    crc   = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = kTable[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

namespace detail {
inline std::atomic<int>& hixlChecksumOverride() {
    static std::atomic<int> state{-1};
    return state;
}
}  // namespace detail

inline void setHixlChecksumEnabledForTest(bool enabled) {
    detail::hixlChecksumOverride().store(enabled ? 1 : 0, std::memory_order_relaxed);
}

inline void resetHixlChecksumOverrideForTest() {
    detail::hixlChecksumOverride().store(-1, std::memory_order_relaxed);
}

// Test-mode block CRC32 verification switch (default off; zero production overhead).
inline bool hixlChecksumEnabled() {
    const int override_val = detail::hixlChecksumOverride().load(std::memory_order_relaxed);
    if (override_val >= 0) {
        return override_val != 0;
    }
    static const bool kEnvEnabled = []() {
        const char* env = std::getenv("RTP_LLM_HIXL_VERIFY_CHECKSUM");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return kEnvEnabled;
}

}  // namespace rtp_llm
