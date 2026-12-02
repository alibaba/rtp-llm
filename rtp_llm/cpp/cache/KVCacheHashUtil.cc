#include "rtp_llm/cpp/cache/KVCacheHashUtil.h"

#include <algorithm>
#include <limits>

#include "rtp_llm/cpp/utils/HashUtil.h"

namespace rtp_llm {
namespace {

int64_t hashCacheBlock(int64_t seed, const CompleteTokenIds& ids, const int32_t* tokens, int begin, int count) {
    auto       hash     = hashInt64Array(seed, tokens, tokens + count);
    const auto identity = ids.multimodalCacheIdentity(begin, count);
    return identity.empty() ? hash : hashInt64Array(hash, identity.data(), identity.data() + identity.size());
}

void appendCacheKeys(CacheKeysType& keys, CompleteTokenIds& token_ids, int row,
                     int seq_size_per_block, int seq_len, int total_blocks, int64_t initial_hash) {
    const auto* tokens = token_ids.data(row);
    auto hash = keys.empty() ? initial_hash : keys.back();
    for (int index = static_cast<int>(keys.size()); index < total_blocks; ++index) {
        const int pos = index * seq_size_per_block;
        const int block_len = std::min(seq_size_per_block, seq_len - pos);
        hash                = hashCacheBlock(hash, token_ids, tokens + pos, pos, block_len);
        keys.push_back(hash);
    }
}

}  // namespace

CacheKeyType cacheKeyAtEndpoint(const CompleteTokenIds& request,
                                const std::vector<int>& original_tokens,
                                const CacheKeysType&    base_keys,
                                size_t                  endpoint,
                                size_t                  base,
                                int64_t                 initial_hash) {
    RTP_LLM_CHECK(base > 0 && endpoint > 0 && endpoint <= original_tokens.size());
    const auto begin = ((endpoint - 1) / base) * base;
    const auto seed  = begin ? base_keys.at(begin / base - 1) : initial_hash;
    return hashCacheBlock(seed, request, original_tokens.data() + begin, begin, endpoint - begin);
}

bool matchesSourceCacheKey(const CompleteTokenIds& request,
                           const CacheKeysType&    base_keys,
                           int                     base_block_tokens,
                           int64_t                 initial_hash,
                           size_t                  begin,
                           const std::vector<int>& source_tokens,
                           CacheKeyType            source_key) {
    if (base_block_tokens <= 0 || begin >= static_cast<size_t>(request.seqLength()) || source_tokens.empty()
        || source_tokens.size() > static_cast<size_t>(std::numeric_limits<int>::max()) - begin) {
        return false;
    }
    const auto base = static_cast<size_t>(base_block_tokens);
    if (begin % base != 0 || begin / base > base_keys.size()) {
        return false;
    }
    int64_t hash = begin == 0 ? initial_hash : base_keys[begin / base - 1];
    for (size_t offset = 0; offset < source_tokens.size(); offset += base) {
        const size_t count = std::min(base, source_tokens.size() - offset);
        hash               = hashCacheBlock(hash, request, source_tokens.data() + offset, begin + offset, count);
    }
    return hash == source_key;
}

void initCacheKeys(BatchKVCacheResourcePtr batch_kv_cache_resource,
                   CompleteTokenIdsPtr     complete_token_ids,
                   int                     seq_size_per_block,
                   int64_t                 initial_hash) {
    const int batch_size = batch_kv_cache_resource->batchSize();
    const int seq_len    = complete_token_ids->seqLength();

    // Initial fill: compute cache_keys for all blocks, including the final partial block.
    const int desired_blocks = (seq_len + seq_size_per_block - 1) / seq_size_per_block;  // ceil

    for (int i = 0; i < batch_size; ++i) {
        batch_kv_cache_resource->clearCacheKeys(i);

        appendCacheKeys(batch_kv_cache_resource->cacheResource(i).cacheKeys(), *complete_token_ids, i,
                        seq_size_per_block, seq_len, desired_blocks, initial_hash);
    }

    batch_kv_cache_resource->setLastBlockAligned(seq_len % seq_size_per_block == 0);
    for (int i = 0; i < batch_size; ++i) {
        batch_kv_cache_resource->cacheResource(i).ensureLinearBlockDependencies();
    }
    batch_kv_cache_resource->markCacheKeysInitialized();
}

void updateCacheKeys(BatchKVCacheResourcePtr batch_kv_cache_resource,
                     CompleteTokenIdsPtr     complete_token_ids,
                     int                     seq_size_per_block,
                     int64_t                 initial_hash,
                     bool                    include_partial_block) {
    const int batch_size = batch_kv_cache_resource->batchSize();
    const int seq_len    = complete_token_ids->seqLength();

    const int full_blocks = seq_len / seq_size_per_block;
    const int total_blocks = full_blocks + (include_partial_block && seq_len % seq_size_per_block != 0);
    if (include_partial_block) {
        for (int i = 0; i < batch_size; ++i) {
            const auto& keys = batch_kv_cache_resource->cacheKeys(i);
            const size_t full_keys = keys.size() - (!batch_kv_cache_resource->lastBlockAligned() && !keys.empty());
            if (full_keys > static_cast<size_t>(full_blocks)) {
                // A shortened history invalidates the old key suffix.
                initCacheKeys(batch_kv_cache_resource, complete_token_ids, seq_size_per_block, initial_hash);
                return;
            }
        }
    }
    for (int i = 0; i < batch_size; ++i) {
        auto& keys = batch_kv_cache_resource->cacheResource(i).cacheKeys();
        // The old partial key cannot seed a new complete block.
        if (!batch_kv_cache_resource->lastBlockAligned() && !keys.empty()) {
            keys.pop_back();
        }
        appendCacheKeys(keys, *complete_token_ids, i, seq_size_per_block, seq_len, total_blocks, initial_hash);
    }

    // Default callers retain the original full-block-only contract.
    batch_kv_cache_resource->setLastBlockAligned(!include_partial_block || seq_len % seq_size_per_block == 0);
    for (int i = 0; i < batch_size; ++i) {
        batch_kv_cache_resource->cacheResource(i).ensureLinearBlockDependencies();
    }
    batch_kv_cache_resource->markCacheKeysInitialized();
}

CacheKeysType buildDecodePublicationKeys(CompleteTokenIds& tokens, int seq_size_per_block,
                                         size_t computed_end, int64_t initial_hash,
                                         const BatchKVCacheResource* append_only_source) {
    const int seq_len = tokens.seqLength();
    const int blocks = static_cast<int>(std::min(computed_end, static_cast<size_t>(seq_len))) / seq_size_per_block;
    CacheKeysType keys;
    keys.reserve(blocks);
    if (append_only_source && append_only_source->cacheKeysInitialized()) {
        const auto& source = append_only_source->cacheKeys(0);
        const auto complete = source.size() - (!append_only_source->lastBlockAligned() && !source.empty());
        if (complete <= static_cast<size_t>(seq_len / seq_size_per_block)) {
            keys.assign(source.begin(), source.begin() + std::min(complete, static_cast<size_t>(blocks)));
        }
    }
    appendCacheKeys(keys, tokens, 0, seq_size_per_block, seq_len, blocks, initial_hash);
    return keys;
}

void dropLastPartialBlock(BatchKVCacheResourcePtr batch_kv_cache_resource) {
    if (batch_kv_cache_resource->lastBlockAligned()) {
        return;
    }
    batch_kv_cache_resource->popBackAllBatchCacheKeys();
    batch_kv_cache_resource->setLastBlockAligned(true);
}

}  // namespace rtp_llm
