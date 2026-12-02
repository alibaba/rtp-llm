#pragma once

#include <cstddef>

namespace rtp_llm {

struct BackingLayout {
    size_t payload_bytes{0};
    size_t storage_bytes{0};
    size_t pool_stride{0};
    bool   crc_enabled{false};
};

inline constexpr size_t kDefaultCrcSlotsPerWorkLoop = 8;

}
