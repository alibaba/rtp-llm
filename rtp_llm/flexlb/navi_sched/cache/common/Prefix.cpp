#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>

#include "common/Prefix.h"

namespace navi_sched {
namespace cache {
namespace {
bool validDigest(const std::string &value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}
} // namespace

std::string prefixRoot(const std::string &keyHash, const std::string &generation) {
    if (!validDigest(keyHash) || generation.empty()) {
        throw std::invalid_argument("invalid prefix identity");
    }
    std::string bytes;
    appendField(bytes, "navi_sched.cache.prefix.v1");
    appendField(bytes, keyHash);
    appendField(bytes, generation);
    return sha256(bytes);
}

std::string Chunk::calculateHash() const {
    if (version != 1 || !validDigest(keyHash) || generation.empty() || attemptId.empty() ||
        !validDigest(previousHash) || !validDigest(contentHash) || length == 0 ||
        offset > std::numeric_limits<uint64_t>::max() - length) {
        throw std::invalid_argument("invalid chunk header");
    }
    std::string bytes;
    appendField(bytes, "navi_sched.cache.chunk.v1");
    appendField(bytes, keyHash);
    appendField(bytes, generation);
    appendField(bytes, attemptId);
    appendUint64(bytes, index);
    appendUint64(bytes, offset);
    appendUint64(bytes, length);
    appendField(bytes, previousHash);
    appendField(bytes, contentHash);
    return sha256(bytes);
}

bool Chunk::validFor(const NaviSchedCacheKey &key, const std::string &bytes) const {
    try {
        return keyHash == key.hash() && length == bytes.size() &&
               contentHash == sha256(bytes) && chainHash == calculateHash();
    } catch (const std::invalid_argument &) {
        return false;
    }
}

bool PrefixCollector::add(const Chunk &chunk, const std::string &bytes) {
    if (!chunk.validFor(_key, bytes)) { return false; }
    _chunks.push_back(ChunkData{chunk, bytes});
    return true;
}

Prefix PrefixCollector::finish() const {
    // Only the small pointer index is sorted; block contents are never rehashed as a whole value.
    std::vector<const ChunkData *> ordered;
    ordered.reserve(_chunks.size());
    for (const auto &item : _chunks) { ordered.push_back(&item); }
    std::sort(ordered.begin(), ordered.end(), [](const ChunkData *a, const ChunkData *b) {
        return a->chunk.index < b->chunk.index;
    });
    struct Link { const ChunkData *data; const Link *previous; };
    std::map<std::string, Link> connected;
    const Link *best = nullptr;
    for (const auto *item : ordered) {
        const auto &chunk = item->chunk;
        const Link *previous = nullptr;
        if (chunk.index == 0) {
            if (chunk.offset != 0 || chunk.previousHash != prefixRoot(chunk.keyHash, chunk.generation)) {
                continue;
            }
        } else {
            auto found = connected.find(chunk.previousHash);
            if (found == connected.end()) {
                continue;
            }
            previous = &found->second;
            const auto &parent = previous->data->chunk;
            if (parent.generation != chunk.generation || parent.index + 1 != chunk.index ||
                parent.offset + parent.length != chunk.offset) {
                continue;
            }
        }
        auto inserted = connected.emplace(chunk.chainHash, Link{item, previous});
        const Link *candidate = &inserted.first->second;
        if (!best || chunk.offset + chunk.length > best->data->chunk.offset + best->data->chunk.length ||
            (chunk.offset + chunk.length == best->data->chunk.offset + best->data->chunk.length &&
             chunk.chainHash < best->data->chunk.chainHash)) {
            best = candidate;
        }
    }
    Prefix result;
    if (!best) {
        return result;
    }
    result.generation = best->data->chunk.generation;
    result.lastHash = best->data->chunk.chainHash;
    result.chunkCount = best->data->chunk.index + 1;
    std::vector<const ChunkData *> path;
    for (auto *link = best; link; link = link->previous) {
        path.push_back(link->data);
    }
    result.bytes.reserve(best->data->chunk.offset + best->data->chunk.length);
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        result.bytes.append((*it)->bytes);
    }
    return result;
}

Prefix assemblePrefix(const NaviSchedCacheKey &key, const std::vector<ChunkData> &chunks) {
    PrefixCollector collector(key);
    for (const auto &item : chunks) { collector.add(item.chunk, item.bytes); }
    return collector.finish();
}
} // namespace cache
} // namespace navi_sched
