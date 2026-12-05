#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <cstdint>

#include "rtp_llm/cpp/cache/BlockInfo.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/CacheTier.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"

namespace rtp_llm {

class AsyncContext;

class CompleteTokenIds;
using CompleteTokenIdsPtr = std::shared_ptr<CompleteTokenIds>;

typedef int32_t          GroupIdType;
typedef std::vector<int> LayerIdsType;

struct BlockAddrInfo {
    void* kv_addr       = nullptr;
    void* kv_scale_addr = nullptr;
};

struct KVCacheInfo {
    size_t                    available_kv_cache = 0;
    size_t                    total_kv_cache     = 0;
    size_t                    block_size         = 0;
    std::vector<CacheKeyType> cached_keys;
    int64_t                   version = -1;
};

struct BlockIdPair {
    BlockIdxType src;
    BlockIdxType dst;
};

struct TaggedBlockIdPair {
    std::string  tag;
    BlockIdxType src;
    BlockIdxType dst;
    // Only beam tail COW knows the valid prefix. Zero retains whole-block semantics.
    int32_t valid_tokens = 0;
};

// Process-local tensor representation. group_id is resolved from a stable tag
// immediately before execution and is never used as an external identity.
struct GroupBlockIdPair {
    GroupIdType  group_id;
    BlockIdxType src;
    BlockIdxType dst;
};

static_assert(sizeof(GroupBlockIdPair) == 3 * sizeof(int32_t),
              "GroupBlockIdPair must match the three-column int32 tensor layout");

// Request lifecycle policy shared by allocation and peak admission planning.
// Committed reclamation preserves prefill checkpoints; a verified decode handoff
// never materializes historical Linear checkpoints in the first place.
enum class LinearCachePolicy : uint8_t {
    KEEP_HISTORY,
    RECLAIM_COMMITTED,
    TAIL_ONLY,
};

inline bool reuseCacheForGroup(bool reuse_cache, CacheGroupType group_type, LinearCachePolicy linear_cache_policy) {
    return reuse_cache
           && !(group_type == CacheGroupType::LINEAR && linear_cache_policy == LinearCachePolicy::TAIL_ONLY);
}

struct MallocInfo {
    BatchKVCacheResourcePtr batch_kv_cache_resource;
    CompleteTokenIdsPtr     complete_token_ids;
    int64_t                 request_id          = 0;
    bool                    verbose             = true;  // for failed log
    bool                    reuse_cache         = true;
    bool                    enable_cache_lookup = true;
    // Sparse tail-group cleanup is only valid for incremental allocation.
    // Prefill init keeps reused prefix slots intact because model-path kernels
    // still read them by prefix_length.
    bool enable_remove_skipped_blocks = true;
    // Override for incrMalloc's seqLength read; -1 = fall back to complete_token_ids->seqLength().
    // Lets the state machine feed the publish-time value instead of racing with the async worker.
    int incr_seq_len_override = -1;
    bool enable_storage_backend = true;
    // Verified PD decode handoff: keep FULL prefix reuse, but do not match,
    // materialize, or publish LINEAR checkpoint blocks.  Keep this field after
    // the legacy aggregate fields above for positional initialization safety.
    bool pd_decode_linear_tail_only = false;

    // Request-level linear history policy, mirroring
    // StreamCacheResource::linearCachePolicy: only RECLAIM_COMMITTED requests
    // keep their whole linear history across decode steps (the
    // committed-watermark path owns retirement); every other policy folds to
    // the retained decode tail exactly like base.  Passed through MallocInfo
    // so the allocator cleanup and the estimators share one predicate.
    LinearCachePolicy linear_cache_policy = LinearCachePolicy::KEEP_HISTORY;

    // Initial chunk admission reserves fixed sparse banks for this maximum grant.
    int max_chunk_tokens = 0;

    // Reserve every intervening destination up to the length bound without
    // pruning pages that an unfinished decode round may still use.
    bool preserve_inflight = false;

    int incrSeqLen() const;
};

// Separates "the pools are momentarily full, retry later" from "this request can never fit".
// A RETRYABLE failure keeps the stream WAITING instead of erroring it out under cache pressure.
enum class MallocStatus : uint8_t {
    NONE = 0,
    RETRYABLE_RESOURCE_EXHAUSTED,
    PERMANENT_RESOURCE_EXHAUSTED,
    INTERNAL_ERROR,
};

struct ReuseAccounting {
    struct Match {
        size_t  index;
        int64_t publication_version;
    };
    std::vector<Match> unaccounted_blocks;

    size_t unaccountedBlocks(size_t reused_blocks) const {
        auto end = std::lower_bound(unaccounted_blocks.begin(), unaccounted_blocks.end(), reused_blocks,
                                    [](const Match& match, size_t limit) { return match.index < limit; });
        return end - unaccounted_blocks.begin();
    }
};

struct MallocResult {
    MallocResult() = default;

    MallocResult(bool success, int reuse_len, int64_t match_cost_time_us = 0, MallocStatus status = MallocStatus::NONE):
        success(success),
        reuse_len(reuse_len),
        match_cost_time_us(match_cost_time_us),
        // A success never carries a failure status, and a failure that forgot to
        // classify itself is surfaced as an internal error rather than NONE.
        status(success                      ? MallocStatus::NONE :
               status == MallocStatus::NONE ? MallocStatus::INTERNAL_ERROR :
                                              status) {}

    MallocResult(bool success, int reuse_len, int64_t match_cost_time_us, std::shared_ptr<AsyncContext> async_context):
        success(success),
        reuse_len(reuse_len),
        match_cost_time_us(match_cost_time_us),
        status(success ? MallocStatus::NONE : MallocStatus::INTERNAL_ERROR),
        async_context(std::move(async_context)) {}

    bool         success            = false;
    int          reuse_len          = 0;
    int64_t      match_cost_time_us = 0;
    MallocStatus status             = MallocStatus::INTERNAL_ERROR;

    std::shared_ptr<AsyncContext> async_context = nullptr;
    ReuseAccounting               reuse_accounting;

    // Lower-tier reuse is published only after async_context completes.

    int64_t match_end_time_us       = 0;
    int64_t malloc_begin_time_us    = 0;
    int64_t load_prepare_latency_us = 0;
    int64_t device_input_length     = 0;
    bool    load_attempted          = false;
};

struct FreeInfo {
    BatchKVCacheResourcePtr batch_kv_cache_resource;
    CompleteTokenIdsPtr     complete_token_ids;

    int64_t request_id = 0;
};

struct InsertInfo {
    BatchKVCacheResourcePtr batch_kv_cache_resource;
    CompleteTokenIdsPtr     complete_token_ids;
    bool                    is_resident;
    Tier                    target_tier{Tier::DEVICE};
    std::optional<int64_t>  request_id{std::nullopt};
    // Keep FULL insertion while excluding LINEAR blocks for a PD decode
    // handoff whose linear state is supplied by the prefill side.
    bool pd_decode_linear_tail_only = false;
    ReuseAccounting reuse_accounting{};
    int prompt_len           = -1;  // Original prompt tokens; detects decoded final uncomputed token.
    int max_computed_seq_len = -1;  // Upper bound on computed KV/linear tokens (chunked prefill).
};

}  // namespace rtp_llm
