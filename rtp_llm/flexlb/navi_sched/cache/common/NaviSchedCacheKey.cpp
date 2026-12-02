#include <stdexcept>

#include <openssl/sha.h>

#include "common/NaviSchedCacheKey.h"

namespace navi_sched {
namespace cache {

void appendUint64(std::string &bytes, uint64_t value) {
    for (int shift = 56; shift >= 0; shift -= 8) {
        bytes.push_back(static_cast<char>((value >> shift) & 255));
    }
}

void appendField(std::string &bytes, const std::string &value) {
    appendUint64(bytes, value.size());
    bytes.append(value);
}

std::string sha256(const std::string &bytes) {
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size(), digest);
    static constexpr char HEX[] = "0123456789abcdef";
    std::string result;
    result.reserve(2 * SHA256_DIGEST_LENGTH);
    for (unsigned char value : digest) {
        result.push_back(HEX[value >> 4]);
        result.push_back(HEX[value & 15]);
    }
    return result;
}
} // namespace cache

std::string NaviSchedCacheKey::encode() const {
    if (version != 1 || tenantId.empty() || namespaceName.empty() || key.empty()) {
        throw std::invalid_argument("cache key requires version 1 and nonempty tenant, namespace and key");
    }
    std::string bytes;
    cache::appendField(bytes, "navi_sched.cache.key");
    cache::appendUint64(bytes, version);
    cache::appendField(bytes, tenantId);
    cache::appendField(bytes, namespaceName);
    cache::appendField(bytes, key);
    cache::appendUint64(bytes, attributes.size());
    for (const auto &entry : attributes) {
        cache::appendField(bytes, entry.first);
        cache::appendField(bytes, entry.second);
    }
    return bytes;
}

std::string NaviSchedCacheKey::hash() const {
    return cache::sha256(encode());
}
} // namespace navi_sched
