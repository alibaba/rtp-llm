#pragma once

#include "common/Prefix.h"

namespace navi_sched {
namespace cache {
// Metadata required to copy a committed chunk without consulting its catalog.
struct StoredChunk {
    uint32_t wireVersion = 2;
    Chunk chunk;
    std::string parentHash;
    std::string filePath;
    std::string groupGeneration;
    int64_t expiresAtUs = 0;
    bool migrationComplete = false;
};
} // namespace cache
} // namespace navi_sched
