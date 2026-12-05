#pragma once

#include <cstddef>
#include <cstdint>

namespace rtp_llm::qsa {

struct HostGatherPage {
    const uint8_t* mapped_record;
    uint64_t       generation;
    size_t         payload_bytes;
    uint64_t       directory_generation;
};

}  // namespace rtp_llm::qsa
