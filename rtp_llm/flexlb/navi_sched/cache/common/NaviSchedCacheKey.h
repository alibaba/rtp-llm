#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace navi_sched {

struct NaviSchedCacheKey {
    uint32_t version = 1;
    std::string tenantId;
    std::string namespaceName;
    std::string key;
    std::map<std::string, std::string> attributes;
    std::string filePath;

    // Recomputed from the current fields; callers cannot supply the lookup digest.
    std::string encode() const;
    std::string hash() const;
};

namespace cache {
std::string sha256(const std::string &bytes);
std::string fileKeyHash(const std::string &parentHash, const std::string &filePath);
void appendUint64(std::string &bytes, uint64_t value);
void appendField(std::string &bytes, const std::string &value);
} // namespace cache
} // namespace navi_sched
