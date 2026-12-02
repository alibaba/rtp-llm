#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "common/NaviSchedCacheKey.h"

namespace navi_sched {
namespace cache {

struct Chunk {
    uint32_t version = 1;
    std::string keyHash;
    std::string generation;
    std::string attemptId;
    uint64_t index = 0;
    uint64_t offset = 0;
    uint64_t length = 0;
    std::string previousHash;
    std::string contentHash;
    std::string chainHash;

    std::string calculateHash() const;
    bool validFor(const NaviSchedCacheKey &key, const std::string &bytes) const;
};

struct ChunkData {
    Chunk chunk;
    std::string bytes;
};

struct Prefix {
    std::string generation;
    std::string lastHash;
    uint64_t chunkCount = 0;
    std::string bytes;
};

// Owns immutable, already verified copies. Payload validation happens once as
// each replica arrives; graph assembly never accepts caller-supplied trust flags.
class PrefixCollector {
public:
    explicit PrefixCollector(const NaviSchedCacheKey &key) : _key(key) {}
    bool add(const Chunk &chunk, const std::string &bytes);
    Prefix finish() const;
private:
    NaviSchedCacheKey _key;
    std::vector<ChunkData> _chunks;
};

std::string prefixRoot(const std::string &keyHash, const std::string &generation);
// Inputs may include duplicate replicas, branches and corrupt or missing chunks.
// Only complete verified chunks in a linked prefix are returned.
Prefix assemblePrefix(const NaviSchedCacheKey &key, const std::vector<ChunkData> &chunks);
} // namespace cache
} // namespace navi_sched
