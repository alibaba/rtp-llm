#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/models_py/bindings/core/OpData.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/SingleTypeCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadAsyncContext.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include <unordered_map>
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include "rtp_llm/cpp/cache/DeviceBlockPoolConfigHelper.h"

namespace rtp_llm {
namespace {

BlockIndicesType validReferenceBlocks(const BlockIndicesType& blocks) {
    BlockIndicesType valid_blocks;
    for (auto block : blocks) {
        if (!isNullBlockIdx(block) && block > 0) {
            valid_blocks.push_back(block);
        }
    }
    return valid_blocks;
}

// Rounding a writeback endpoint down can require older SWA or LINEAR state.
// This margin only affects source retention, not the receiver's planned tail.
int writebackExtraTailBlocks(int alignment_tokens, const SingleTypeCacheManager& group) {
    if (alignment_tokens <= 1 || !group.prefixReuseEnabled()) {
        return 0;
    }
    const auto type = group.policy().group_type;
    if (type != CacheGroupType::SWA && type != CacheGroupType::LINEAR) {
        return 0;
    }
    const int group_tokens = group.seqSizePerBlock();
    RTP_LLM_CHECK(group_tokens > 0);
    if (type == CacheGroupType::LINEAR) {
        return (alignment_tokens - 1) / group_tokens;
    }
    return 1 + (alignment_tokens - 2) / group_tokens;
}

// CP shard helpers: when mapper is null/passthrough, all helpers no-op.
inline CacheKeysType cpCanonicalCacheKeys(const std::shared_ptr<CPSlotMapper>& mapper, const CacheKeysType& full) {
    return (mapper && mapper->isSharded()) ? mapper->canonicalCacheKeys(full) : full;
}

inline bool
cpBlockRoundRobinGroup(const std::shared_ptr<CPSlotMapper>& mapper, const CacheConfig& config, std::string_view tag) {
    return mapper && mapper->isSharded() && mapper->blockRoundRobinGroup(config, tag);
}

inline int cpEffectiveSeqLenForGroup(const std::shared_ptr<CPSlotMapper>& mapper,
                                     const CacheConfig&                   config,
                                     std::string_view                     tag,
                                     int                                  seq_len) {
    return cpBlockRoundRobinGroup(mapper, config, tag) ? mapper->effectiveSeqLenForAlloc(config, tag, seq_len) :
                                                         seq_len;
}

inline int cpEffectiveSeqLenForReserve(const std::shared_ptr<CPSlotMapper>& mapper,
                                       const CacheConfig&                   config,
                                       std::string_view                     tag,
                                       int                                  seq_len) {
    return (mapper && mapper->isSharded()) ? mapper->effectiveSeqLenForAlloc(config, tag, seq_len) : seq_len;
}

inline bool skipLinearForRequest(const MallocInfo& malloc_info, const CacheConfig& config, const std::string& tag) {
    return malloc_info.pd_decode_linear_tail_only && config.group(tag).policy.group_type == CacheGroupType::LINEAR;
}

inline bool reuseEnabledForGroup(const MallocInfo& malloc_info, const CacheConfig& config, const std::string& tag) {
    return reuseCacheForGroup(malloc_info.reuse_cache,
                              config.group(tag).policy.group_type,
                              malloc_info.pd_decode_linear_tail_only ? LinearCachePolicy::TAIL_ONLY :
                                                                       LinearCachePolicy::KEEP_HISTORY);
}

RequiredPositions chunkCachePositions(const MallocInfo& malloc_info, const GroupBase& group, int reserve_tokens) {
    RequiredPositions positions;
    const int         seq_len = malloc_info.incrSeqLen();
    const auto        count   = group.chunkCacheBlockCount(seq_len,
                                                  malloc_info.max_chunk_tokens,
                                                  malloc_info.reuse_cache,
                                                  reserve_tokens);
    if (count > 0) {
        const size_t slots = (static_cast<size_t>(seq_len) + group.seqSizePerBlock() - 1) / group.seqSizePerBlock();
        for (size_t pos = slots - count; pos < slots; ++pos) {
            positions.insert(pos);
        }
    }
    return positions;
}

RequiredPositions chunkRequiredPositions(const MallocInfo&             malloc_info,
                                         const SingleTypeCacheManager& group,
                                         int                           reserve_tokens,
                                         const RequiredPositions&      base_positions = {}) {
    auto        required_positions = base_positions;
    const auto& blocks = malloc_info.batch_kv_cache_resource->blocks(0, group.tag());
    for (const size_t pos : chunkCachePositions(malloc_info, group.config(), reserve_tokens)) {
        if (!malloc_info.reuse_cache || pos >= blocks.size() || isNullBlockIdx(blocks[pos])) {
            required_positions.insert(pos);
        }
    }
    return required_positions;
}

bool isMutableLinearReplayGroup(const CacheConfig& config, const KVCacheResource& resource, int group_id) {
    return config.isLinearReplayGroup(group_id)
           && resource.linearReplayPrefixLimit(config.groupTags()[static_cast<size_t>(group_id)])
                  != std::numeric_limits<size_t>::max();
}

int replayTailNeedBlocks(const KVCacheResource& resource, const GroupBase& group, int seq_len) {
    const auto& blocks = resource.blocks(group.tag);
    const int slots = std::max(0, (seq_len + static_cast<int>(group.seqSizePerBlock()) - 1)
                             / static_cast<int>(group.seqSizePerBlock()));
    int need = 0;
    for (int position = std::max(0, slots - 2); position < slots; ++position) {
        if (static_cast<size_t>(position) >= blocks.size()
            || isNullBlockIdx(blocks[static_cast<size_t>(position)])) {
            ++need;
        }
    }
    return need;
}

void appendPoolSummary(std::ostringstream&          os,
                       bool&                        has_any,
                       int                          group_id,
                       const std::string&           tag,
                       CacheGroupType               group_type,
                       const DeviceBlockPoolConfig& pool_config) {
    static constexpr double kBytesPerMB = 1024.0 * 1024.0;
    if (has_any) {
        os << "; ";
    }
    has_any = true;
    os << "pool_name=" << pool_config.pool_name << ", group_id=" << group_id << ", tag=" << tag
       << ", type=" << cacheGroupTypeName(group_type) << ", size=" << pool_config.total_size_bytes << " bytes("
       << std::fixed << std::setprecision(2) << static_cast<double>(pool_config.total_size_bytes) / kBytesPerMB
       << " MB)"
       << ", blocks=" << pool_config.physical_block_count;
}

}  // namespace

CoordinatorCacheManager::~CoordinatorCacheManager() {
    // Deferred matching uses this allocator without retaining its ownership.
    // Close those callbacks while every allocation member is still alive.
    if (block_tree_cache_) {
        block_tree_cache_->shutdownLoads();
    }
}

bool CoordinatorCacheManager::init() {
    RTP_LLM_CHECK_WITH_INFO(doInit(), "init failed");

    const int64_t reserve_ratio = reserve_block_ratio_;
    if (reserve_ratio > 0) {
        const size_t reservable_blocks = reservableFreeBlocksNum();
        const size_t reserve_blocks = static_cast<size_t>(reserve_ratio) * reservable_blocks / static_cast<size_t>(100);
        reserve_block_num_          = reserve_blocks;
        RTP_LLM_LOG_INFO(
            "CoordinatorCacheManager set reserve blocks: ratio=%ld%% reserve_blocks=%zu reservable_free_blocks=%zu",
            reserve_ratio,
            reserve_blocks,
            reservable_blocks);
    } else {
        reserve_block_num_ = 0;
    }

    for (size_t id = 0; id < group_block_pools_.size(); ++id) {
        const auto& pool = group_block_pools_[id];
        if (pool) {
            const auto& group = config_.groups()[id];
            RTP_LLM_LOG_INFO("cache pool capacity: pool_name=%s tag=%s weight=%u physical_blocks=%u "
                             "usable_blocks=%zu bytes=%zu reserve_blocks=%zu",
                             pool->poolName().c_str(),
                             group.tag.c_str(),
                             config_.blockWeight(group.tag),
                             group.block_num,
                             pool->totalBlocksNum(),
                             pool->getTotalSizeBytes(),
                             reserveBlocksForPool(id));
        }
    }
    return true;
}

ErrorInfo CoordinatorCacheManager::populateMatchedBlocks(const BlockTreeMatchResult& match_result,
                                                         KVCacheResource&            resource) const {
    using ResourceSlot = std::pair<std::string, size_t>;
    std::map<ResourceSlot, BlockIdxType> assignments;
    const int                            cp_size = cp_slot_mapper_ ? cp_slot_mapper_->cpSize() : 1;

    // check that all matched blocks are not conflicting with the current resource, and collect the matched blocks into
    // the resource.
    const auto collect_blocks =
        [&](size_t group_set_id, size_t path_index, const BlockIndicesType& blocks) -> ErrorInfo {
        const auto& group_tags = block_tree_cache_->groupSets()[group_set_id]->groupTags();
        for (size_t member = 0; member < group_tags.size(); ++member) {
            const auto& tag      = group_tags[member];
            const auto& target   = resource.blocks(tag);
            const auto  position = loadTargetPosition(path_index, tag, cp_slot_mapper_, cp_size);
            if (position >= target.size()) {
                return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED, "matched KV cache position out of range");
            }
            const auto current = target[position];
            if (!isNullBlockIdx(current) && current != blocks[member]) {
                return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED, "matched KV cache block changed");
            }
            if (!assignments.emplace(ResourceSlot{tag, position}, blocks[member]).second) {
                return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED, "duplicate matched KV cache block mapping");
            }
        }
        return ErrorInfo::OkStatus();
    };

    const auto fail = [&](const ErrorInfo& error) {
        releaseMatchedBlockReferences(match_result);
        return error;
    };

    for (const auto& matched_resource : match_result.matched_device_resources) {
        const size_t first = match_result.matched_device_blocks - matched_resource.node_blocks.size();
        for (size_t i = 0; i < matched_resource.node_blocks.size(); ++i) {
            const auto error =
                collect_blocks(matched_resource.group_set_id, first + i, matched_resource.node_blocks[i].second);
            if (error.hasError()) {
                return fail(error);
            }
        }
    }
    if (const auto& context = match_result.async_context) {
        for (size_t i = 0; i < context->loadDescs().size(); ++i) {
            const auto& desc = context->loadDescs()[i];
            if (desc.source_tier == Tier::DEVICE) {
                const auto error = collect_blocks(desc.group_set_id, desc.path_index, desc.source_blocks);
                if (error.hasError()) {
                    return fail(error);
                }
            } else if (context->joinedLoads()[i]) {
                const auto error = collect_blocks(desc.group_set_id, desc.path_index, desc.target_blocks);
                if (error.hasError()) {
                    return fail(error);
                }
            }
        }
    }
    for (const auto& [slot, block] : assignments) {
        resource.mutableBlockIds(slot.first).setAt(slot.second, block);
    }
    return ErrorInfo::OkStatus();
}

void CoordinatorCacheManager::releaseMatchedBlockReferences(const BlockTreeMatchResult& match_result) const {
    const auto& group_sets = block_tree_cache_->groupSets();
    if (match_result.async_context) {
        RTP_LLM_CHECK_WITH_INFO(block_tree_cache_->abortPendingLoad(match_result.async_context),
                                "failed to abort rejected KV cache match");
    }
    for (const auto& resource : match_result.matched_device_resources) {
        group_sets[resource.group_set_id]->unreferenceBlocks(resource);
    }
    if (!match_result.async_context) {
        return;
    }
    const auto& load_descs  = match_result.async_context->loadDescs();
    const auto& joined_load = match_result.async_context->joinedLoads();
    for (size_t i = 0; i < load_descs.size(); ++i) {
        const auto& desc = load_descs[i];
        if (!joined_load[i] && desc.source_tier != Tier::DEVICE) {
            continue;
        }
        const auto& blocks = joined_load[i] ? desc.target_blocks : desc.source_blocks;
        group_sets[desc.group_set_id]->unreferenceBlocks(
            MultiNodeResource{desc.group_set_id, Tier::DEVICE, {{desc.node, blocks}}});
    }
}

void CoordinatorCacheManager::WritebackHeldState::ensurePoolLocked(DeviceBlockPool* pool) {
    auto&        state = pools[pool];
    const size_t count = pool->config().physical_block_count;
    if (state.refs.size() < count) {
        state.refs.resize(count, 0);
    }
}

CoordinatorCacheManager::WritebackHeldState::OwnedBlocks
CoordinatorCacheManager::WritebackHeldState::buildOwned(const std::vector<SingleTypeCacheManagerPtr>& groups,
                                                        const KVCacheResource&                        resource) const {
    std::map<DeviceBlockPool*, std::vector<BlockIdxType>> by_pool;
    for (const auto& group : groups) {
        if (!group->prefixReuseEnabled()) {
            continue;
        }
        auto&       pool_blocks = by_pool[group->blockPool().get()];
        const auto& src         = resource.blocks(group->tag());
        pool_blocks.reserve(pool_blocks.size() + src.size());
        for (const auto block : src) {
            if (!isNullBlockIdx(block) && block >= 0) {
                pool_blocks.push_back(block);
            }
        }
    }
    OwnedBlocks owned;
    owned.reserve(by_pool.size());
    for (auto& [pool, blocks] : by_pool) {
        if (blocks.empty()) {
            continue;
        }
        std::sort(blocks.begin(), blocks.end());
        blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
        owned.emplace_back(pool, std::move(blocks));
    }
    return owned;
}

void CoordinatorCacheManager::WritebackHeldState::commitLocked(const OwnedBlocks& owned) noexcept {
    for (const auto& [pool, blocks] : owned) {
        auto& state = pools.find(pool)->second;
        for (const auto block : blocks) {
            if (state.refs[block]++ == 0) {
                ++state.held;
            }
        }
    }
}

void CoordinatorCacheManager::WritebackHeldState::releaseLocked(const OwnedBlocks& owned) noexcept {
    for (const auto& [pool, blocks] : owned) {
        auto& state = pools.find(pool)->second;
        for (const auto block : blocks) {
            if (--state.refs[block] == 0) {
                --state.held;
            }
        }
    }
}

// Caller must hold writeback_held_state_->mutex when max_kv_ratio is set.
ErrorInfo CoordinatorCacheManager::mallocAndBindLoadTargets(
    KVCacheResource&                         resource,
    LoadAsyncContext*                        load_context,
    std::optional<double>                    max_kv_ratio,
    const std::map<DeviceBlockPool*, size_t>& available) const {
    const auto                                         groups  = cacheGroups();
    const int                                          cp_size = cp_slot_mapper_ ? cp_slot_mapper_->cpSize() : 1;
    std::unordered_map<std::string, RequiredPositions> required_positions;
    for (const auto& group : groups) {
        if (!group->prefixReuseEnabled() || group->policy().group_type == CacheGroupType::FULL) {
            continue;
        }
        const size_t blocks = resource.blocks(group->tag()).size();
        const size_t tail   = group->activeTailBlocks();
        const size_t first  = tail > 0 && blocks > tail ? blocks - tail : 0;
        for (size_t index = first; index < blocks; ++index) {
            required_positions[group->tag()].insert(index);
        }
    }
    if (load_context) {
        for (const auto& desc : load_context->loadDescs()) {
            for (const auto& tag : block_tree_cache_->groupSets()[desc.group_set_id]->groupTags()) {
                required_positions[tag].insert(loadTargetPosition(desc.path_index, tag, cp_slot_mapper_, cp_size));
            }
        }
    }
    if (max_kv_ratio) {
        // Slot vectors already cover the final extent: FULL fills every hole,
        // while sparse groups fill only the required tail and local-load positions.
        std::map<DeviceBlockPool*, std::unordered_set<BlockIdxType>> matched;
        std::map<DeviceBlockPool*, size_t>                           missing;
        for (const auto& group : groups) {
            if (!group->prefixReuseEnabled()) {
                continue;
            }
            const auto  pool   = group->blockPool().get();
            auto&       held   = matched[pool];
            const auto& blocks = resource.blocks(group->tag());
            for (size_t i = 0; i < blocks.size(); ++i) {
                if (!isNullBlockIdx(blocks[i])) {
                    held.insert(blocks[i]);
                } else if (group->policy().group_type == CacheGroupType::FULL
                           || required_positions[group->tag()].count(i)) {
                    ++missing[pool];
                }
            }
        }
        for (const auto& [pool, held] : matched) {
            const auto   pool_it  = writeback_held_state_->pools.find(pool);
            const size_t prior    = pool_it != writeback_held_state_->pools.end() ? pool_it->second.held : 0;
            size_t       new_held = 0;
            for (const auto block : held) {
                if (pool_it == writeback_held_state_->pools.end() || block < 0
                    || static_cast<size_t>(block) >= pool_it->second.refs.size()
                    || pool_it->second.refs[block] == 0) {
                    ++new_held;
                }
            }
            const size_t total    = prior + new_held + missing[pool];
            const size_t capacity = std::min(available.at(pool) + prior, pool->totalBlocksNum());
            if (total > 0 && (capacity == 0 || static_cast<double>(total) / capacity >= *max_kv_ratio)) {
                return ErrorInfo(ErrorCode::MALLOC_FAILED, "writeback exceeds available KV budget");
            }
        }
    }
    for (const auto& group : groups) {
        if (!group->prefixReuseEnabled()) {
            continue;
        }
        if (!group->malloc(resource.mutableBlockIds(group->tag()),
                           resource.blocks(group->tag()).size() * group->seqSizePerBlock(),
                           /*enable_reuse_cache=*/false,
                           0,
                           nullptr,
                           required_positions[group->tag()])) {
            return ErrorInfo(ErrorCode::MALLOC_FAILED, "failed to materialize matched KV cache blocks");
        }
    }
    if (!load_context) {
        return ErrorInfo::OkStatus();
    }
    for (size_t i = 0; i < load_context->loadDescs().size(); ++i) {
        const auto&      desc = load_context->loadDescs()[i];
        BlockIndicesType targets;
        for (const auto& tag : block_tree_cache_->groupSets()[desc.group_set_id]->groupTags()) {
            const auto& blocks   = resource.blocks(tag);
            const auto  position = loadTargetPosition(desc.path_index, tag, cp_slot_mapper_, cp_size);
            if (position >= blocks.size() || isNullBlockIdx(blocks[position])) {
                return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED, "invalid KV cache load target");
            }
            targets.push_back(blocks[position]);
        }
        if (load_context->joinedLoads()[i] && targets != desc.target_blocks) {
            return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED, "joined KV cache load target changed");
        }
        if (!load_context->joinedLoads()[i]) {
            load_context->setTargetBlocks(i, std::move(targets));
        }
    }
    return ErrorInfo::OkStatus();
}

ErrorInfo CoordinatorCacheManager::admitWriteBackDecodeCache(const CacheKeysType&               cache_keys,
                                                             size_t                             required_prefix_blocks,
                                                             KVCacheResourcePtr&                resource,
                                                             size_t&                            start_block,
                                                             std::shared_ptr<LoadAsyncContext>& load_context,
                                                             bool                               require_device_prefix,
                                                             std::optional<double>              max_kv_ratio) {
    resource.reset();
    load_context.reset();
    start_block = 0;
    if (max_kv_ratio && !(*max_kv_ratio >= 0.0 && *max_kv_ratio <= 1.0)) {
        return ErrorInfo(ErrorCode::INVALID_PARAMS, "invalid writeback KV budget ratio");
    }
    if (!block_tree_cache_ || !block_tree_cache_->isDeviceCacheEnabled()
        || allocation_type_ != AllocationType::DEVICE) {
        return ErrorInfo(ErrorCode::INVALID_PARAMS, "external insert requires reusable DEVICE groups");
    }
    const size_t block_size = seqSizePerBlock();
    const size_t cp_size    = cp_slot_mapper_ ? cp_slot_mapper_->cpSize() : 1;
    if (block_size == 0 || cp_size == 0 || cache_keys.size() % cp_size != 0
        || required_prefix_blocks > cache_keys.size()) {
        return ErrorInfo(ErrorCode::INVALID_PARAMS, "external insert requires complete CP canonical units");
    }
    for (const auto& group : config_.topology().groups()) {
        if (!group.policy.enable_prefix_reuse) {
            continue;
        }
        const auto mapping = group.policy.cp_mapping;
        const bool compact_swa =
            group.policy.group_type == CacheGroupType::SWA && mapping == CpBlockMappingMode::COMPACT_LAST_RANK;
        if (group.policy.memory_placement != CacheMemoryPlacement::DEVICE
            || (group.policy.group_type == CacheGroupType::FULL && group.policy.active_tail_blocks != 0)
            || (group.seqSizePerBlock() != block_size
                && !(cp_size > 1 && compact_swa && group.seqSizePerBlock() == block_size * cp_size))
            || (cp_size > 1 && group.policy.group_type == CacheGroupType::FULL
                && mapping != CpBlockMappingMode::BLOCK_ROUND_ROBIN)
            || (cp_size > 1 && group.policy.group_type != CacheGroupType::FULL && mapping != CpBlockMappingMode::NONE
                && !compact_swa)) {
            return ErrorInfo(ErrorCode::INVALID_PARAMS, "unsupported writeback group layout: " + group.tag);
        }
    }
    if (cache_keys.size() > static_cast<size_t>(std::numeric_limits<int>::max() / seqSizePerBlock())) {
        return ErrorInfo(ErrorCode::INVALID_PARAMS, "external insert key range is too large");
    }
    // Share the normal allocator transaction for the capacity snapshot and block allocation.
    std::lock_guard<std::mutex> lock(malloc_mutex_);
    const auto                  groups          = cacheGroups();
    auto                        held_state      = writeback_held_state_;
    auto                        held_by_request = std::make_shared<WritebackHeldState::OwnedBlocks>();
    KVCacheResourcePtr owner(new KVCacheResource, [groups, held_state, held_by_request](KVCacheResource* resource) {
        if (held_by_request->empty()) {
            for (const auto& group : groups) {
                group->unreference(resource->blocks(group->tag()));
            }
        } else {
            std::lock_guard<std::mutex> release_lock(held_state->mutex);
            for (const auto& group : groups) {
                group->unreference(resource->blocks(group->tag()));
            }
            held_state->releaseLocked(*held_by_request);
        }
        delete resource;
    });
    owner->initGroups(config_.topologyPtr());
    owner->setCacheKeys(cache_keys);
    owner->setLastBlockAligned(true);

    // Declare held_lock after owner so early-return destruction unlocks held_state->mutex first.
    std::unique_lock<std::mutex>       held_lock(held_state->mutex);
    std::map<DeviceBlockPool*, size_t> available;
    for (const auto& group : groups) {
        const auto pool = group->blockPool().get();
        if (group->prefixReuseEnabled()) {
            held_state->ensurePoolLocked(pool);
        }
        if (max_kv_ratio && !available.count(pool)) {
            available.emplace(pool, pool->availableBlocksNum());
        }
    }
    BlockTreeMatchResult match_result;
    const auto           tree_keys = cp_size > 1 ? cp_slot_mapper_->canonicalCacheKeys(cache_keys) : cache_keys;

    // step 1. match the existing blocks in the cache, admission control and hold the resource with the matched blocks
    const auto error = block_tree_cache_->matchForExternalInsert(
        tree_keys, required_prefix_blocks / cp_size, match_result, require_device_prefix);
    if (error.hasError()) {
        return error;
    }
    auto         local_load     = match_result.async_context;
    const size_t matched_blocks = local_load ? local_load->localMatchedBlocks() : match_result.matched_device_blocks;
    if (matched_blocks < required_prefix_blocks / cp_size) {
        releaseMatchedBlockReferences(match_result);
        return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED, "prefix_evicted_or_demoted");
    }

    // match() already owns these request references; transfer them into the resource without incrementing again.
    for (const auto& group : groups) {
        const size_t count = tree_keys.empty() ?
                                 0 :
                                 loadTargetPosition(tree_keys.size() - 1, group->tag(), cp_slot_mapper_, cp_size) + 1;
        owner->mutableBlockIds(group->tag()).assign(BlockIndicesType(count, NULL_BLOCK_IDX));
    }

    // step 2. bind the matched blocks to the resource
    const auto populate_error = populateMatchedBlocks(match_result, *owner);
    if (populate_error.hasError()) {
        return populate_error;
    }

    // A fully DEVICE-cached handshake needs neither transfer nor a new KV budget.
    const bool track_writeback_budget = !(matched_blocks == tree_keys.size() && !local_load);
    if (!track_writeback_budget) {
        max_kv_ratio.reset();
    }
    // Check the complete physical demand before allocation can evict cached blocks.
    const auto malloc_error = mallocAndBindLoadTargets(*owner, local_load.get(), max_kv_ratio, available);
    if (malloc_error.hasError()) {
        return malloc_error;
    }
    if (track_writeback_budget) {
        auto owned = held_state->buildOwned(groups, *owner);
        held_state->commitLocked(owned);
        *held_by_request = std::move(owned);
    }
    resource     = std::move(owner);
    start_block  = matched_blocks * cp_size;
    load_context = std::move(local_load);
    return ErrorInfo::OkStatus();
}

ErrorInfo CoordinatorCacheManager::commitWriteBackDecodeCache(const KVCacheResource& resource,
                                                              size_t                 start_block,
                                                              int64_t                deadline_ms) {
    const size_t cp_size = cp_slot_mapper_ ? cp_slot_mapper_->cpSize() : 1;
    if (start_block > resource.cacheKeys().size() || resource.groupNums() != cacheGroups().size()
        || start_block % cp_size != 0 || resource.cacheKeys().size() % cp_size != 0) {
        return ErrorInfo(ErrorCode::INVALID_PARAMS, "unsupported external insert resource");
    }
    const auto& groups = block_tree_cache_->groupSets();
    const auto  tree_keys =
        cp_size > 1 ? cp_slot_mapper_->canonicalCacheKeys(resource.cacheKeys()) : resource.cacheKeys();
    std::vector<std::vector<GroupSetResource>> resources(tree_keys.size(),
                                                         std::vector<GroupSetResource>(groups.size()));
    for (size_t gid = 0; gid < groups.size(); ++gid) {
        for (size_t i = start_block / cp_size; i < resources.size(); ++i) {
            auto& blocks = resources[i][gid].device_blocks;
            for (const auto& tag : groups[gid]->groupTags()) {
                const auto& source   = resource.blocks(tag);
                const auto  position = loadTargetPosition(i, tag, cp_slot_mapper_, cp_size);
                if (source.size() <= position) {
                    return ErrorInfo(ErrorCode::INVALID_PARAMS, "external insert has missing blocks");
                }
                blocks.push_back(source[position]);
            }
            if (groups[gid]->groupType() != CacheGroupType::FULL
                && std::all_of(blocks.begin(), blocks.end(), isNullBlockIdx)) {
                blocks.clear();
            } else if (std::any_of(blocks.begin(), blocks.end(), [](BlockIdxType block) { return block <= 0; })) {
                return ErrorInfo(ErrorCode::INVALID_PARAMS, "external insert has missing blocks");
            }
        }
    }
    return block_tree_cache_->insertExternalBlocks(tree_keys, start_block / cp_size, resources, deadline_ms);
}

int CoordinatorCacheManager::selectBestDpRank(uint64_t eligible_mask, int64_t request_id) const {
    if (num_dp_ranks_ <= 1) {
        return 0;
    }
    int    best_rank  = -1;
    size_t best_avail = 0;
    size_t best_free  = 0;
    const size_t start = static_cast<size_t>(std::max<int64_t>(0, request_id)) % num_dp_ranks_;
    for (size_t offset = 0; offset < num_dp_ranks_; ++offset) {
        const size_t r = (start + offset) % num_dp_ranks_;
        if ((eligible_mask & (1ULL << r)) == 0) {
            continue;
        }
        size_t min_avail = std::numeric_limits<size_t>::max();
        size_t min_free  = std::numeric_limits<size_t>::max();
        for (const auto& pool : group_block_pools_) {
            if (!pool) {
                continue;
            }
            min_avail = std::min(min_avail, pool->availableBlocksNumForRank(r));
            min_free  = std::min(min_free, pool->freeBlocksNumForRank(r));
        }
        if (best_rank < 0 || min_avail > best_avail || (min_avail == best_avail && min_free > best_free)) {
            best_rank  = static_cast<int>(r);
            best_avail = min_avail;
            best_free  = min_free;
        }
    }
    return best_rank;
}

size_t CoordinatorCacheManager::inferDpRankFromResource(const BatchKVCacheResource& resource) const {
    if (num_dp_ranks_ <= 1) {
        return 0;
    }
    for (int b = 0; b < resource.batchSize(); ++b) {
        for (size_t gid = 0; gid < group_block_pools_.size(); ++gid) {
            const auto& pool = group_block_pools_[gid];
            if (!pool) {
                continue;
            }
            const auto& tag = config_.groupTags()[gid];
            for (const BlockIdxType blk : resource.blocks(b, tag)) {
                if (!isNullBlockIdx(blk) && blk > 0) {
                    return pool->blockToRank(blk);
                }
            }
        }
    }
    return 0;
}

MallocResult CoordinatorCacheManager::initMalloc(const MallocInfo& malloc_info) {
    auto try_on_rank = [this](const MallocInfo& resolved_info) -> MallocResult {
        auto finalize_init_failure = [this, &resolved_info](MallocResult result) {
            // Cache matching can satisfy part of a request from lower tiers, so
            // classify capacity only after materialization fails. Use the
            // failure-time snapshot before rollback; freeing first can make a
            // retryable shortage look like an internal error.
            if (result.status == MallocStatus::NONE || result.status == MallocStatus::INTERNAL_ERROR) {
                const auto status =
                    evaluateInitCapacity(resolved_info, reserveBlocksNum(), InitCapacityMode::TOTAL_AND_AVAILABLE);
                result.status = status == MallocStatus::NONE ? MallocStatus::INTERNAL_ERROR : status;
            }
            FreeInfo free_info{resolved_info.batch_kv_cache_resource, resolved_info.complete_token_ids};
            free(free_info);
            return result;
        };

        auto init_result    = initMallocForCommonLen(resolved_info);
        init_result.dp_rank = resolved_info.dp_rank;
        if (resolved_info.batch_kv_cache_resource != nullptr) {
            const CacheKeysType& cache_keys = resolved_info.batch_kv_cache_resource->cacheKeys(0);
            init_result.device_input_length = static_cast<int64_t>(cache_keys.size()) * config_.seq_size_per_block;
        }
        if (!init_result.success) {
            return finalize_init_failure(init_result);
        }

        std::shared_ptr<LoadAsyncContext> load_context =
            std::dynamic_pointer_cast<LoadAsyncContext>(init_result.async_context);
        if (!load_context || !load_context->needBackendMatch()) {
            std::shared_ptr<AsyncContext> pending_async_context = std::move(init_result.async_context);
            auto                          prefill_info          = resolved_info;
            prefill_info.enable_remove_skipped_blocks           = false;
            MallocResult incr_result                            = incrMalloc(prefill_info);
            if (!incr_result.success) {
                if (load_context != nullptr) {
                    load_context->abortPending();
                }
                pending_async_context.reset();
                load_context.reset();
                incr_result.match_cost_time_us  = init_result.match_cost_time_us;
                incr_result.match_end_time_us   = init_result.match_end_time_us;
                incr_result.device_input_length = init_result.device_input_length;
                incr_result.load_attempted      = init_result.load_attempted;
                incr_result.dp_rank             = resolved_info.dp_rank;
                return finalize_init_failure(std::move(incr_result));
            }
            if (pending_async_context != nullptr) {
                load_context = std::dynamic_pointer_cast<LoadAsyncContext>(pending_async_context);
                if (load_context == nullptr || !load_context->commit()) {
                    load_context.reset();
                    pending_async_context.reset();
                    init_result.success   = false;
                    init_result.reuse_len = 0;

                    init_result.async_context = nullptr;
                    return finalize_init_failure(std::move(init_result));
                }
                init_result.async_context = std::move(pending_async_context);
            }
        }

        return init_result;
    };

    if (num_dp_ranks_ <= 1) {
        MallocInfo resolved_info = malloc_info;
        resolved_info.dp_rank    = 0;
        return try_on_rank(resolved_info);
    }

    if (malloc_info.dp_rank >= 0) {
        if (static_cast<size_t>(malloc_info.dp_rank) >= num_dp_ranks_) {
            RTP_LLM_LOG_ERROR("CoordinatorCacheManager::initMalloc invalid dp_rank=%d >= %zu",
                              malloc_info.dp_rank,
                              num_dp_ranks_);
            return MallocResult{false, 0, 0, MallocStatus::INTERNAL_ERROR};
        }
        return try_on_rank(malloc_info);
    }

    int r_prefix = -1;
    if (malloc_info.enable_cache_lookup && block_tree_cache_ && malloc_info.batch_kv_cache_resource != nullptr) {
        const auto&   cp_mapper         = cp_slot_mapper_;
        const int     seq_len           = malloc_info.complete_token_ids->seqLength();
        const int     reuse_unit_tokens = cp_mapper ? cp_mapper->reuseBlockTokens(config_) : seqSizePerBlock();
        CacheKeysType match_keys = cpCanonicalCacheKeys(cp_mapper, malloc_info.batch_kv_cache_resource->cacheKeys(0));
        const size_t  max_keys   = static_cast<size_t>(config_.maxPrefixReuseTokens(seq_len))
                                / static_cast<size_t>(std::max(1, reuse_unit_tokens));
        match_keys.resize(std::min(match_keys.size(), max_keys));
        while (!match_keys.empty()
               && !malloc_info.complete_token_ids->isValidReuseLength(
                   static_cast<int>(match_keys.size()) * reuse_unit_tokens, config_.cache_min_replay_tokens)) {
            match_keys.pop_back();
        }
        r_prefix = block_tree_cache_->findBestPrefixDpRank(
            match_keys, malloc_info.eligible_dp_rank_mask, malloc_info.pd_decode_linear_tail_only);
    }

    const int r_best = selectBestDpRank(malloc_info.eligible_dp_rank_mask, malloc_info.request_id);
    if (r_best < 0) {
        return MallocResult{false, 0, 0, MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED};
    }

    const int  primary_rank  = r_prefix >= 0 ? r_prefix : r_best;
    MallocInfo resolved_info = malloc_info;
    resolved_info.dp_rank    = primary_rank;
    MallocResult result      = try_on_rank(resolved_info);
    if (!result.success && r_prefix >= 0 && r_best != r_prefix
        && result.status == MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED) {
        MallocInfo fallback_info = malloc_info;
        fallback_info.dp_rank    = r_best;
        result                   = try_on_rank(fallback_info);
    }
    return result;
}

size_t CoordinatorCacheManager::heldRequestBlocks(const MallocInfo& malloc_info, std::string_view tag) {
    const auto& resource = malloc_info.batch_kv_cache_resource;
    if (!resource) {
        return 0;
    }
    std::unordered_set<BlockIdxType> held_blocks;
    for (int batch = 0; batch < resource->batchSize(); ++batch) {
        for (const BlockIdxType block : resource->blocks(batch, tag)) {
            if (block > 0 && !isNullBlockIdx(block)) {
                held_blocks.insert(block);
            }
        }
    }
    return held_blocks.size();
}

CoordinatorCacheManager::InitBlockDemand CoordinatorCacheManager::initBlockDemand(const MallocInfo& malloc_info,
                                                                                  size_t            planned_blocks,
                                                                                  std::string_view  tag,
                                                                                  bool              reuse_enabled) {
    const size_t held_blocks = heldRequestBlocks(malloc_info, tag);
    if (reuse_enabled) {
        return {held_blocks, planned_blocks};
    }
    // No-reuse planners already describe the full request. Account only for
    // the portion not represented by the current partial allocation.
    return held_blocks > planned_blocks ? InitBlockDemand{held_blocks - planned_blocks, 0} :
                                          InitBlockDemand{0, planned_blocks - held_blocks};
}

MallocResult CoordinatorCacheManager::malloc(const MallocInfo& malloc_info) {
    // Keep capacity classification and the physical allocations it authorizes
    // in one transaction.  Decode-side P/D admission invokes this entry point
    // from concurrent RPC threads, while running streams can allocate from the
    // engine thread at the same time.
    std::unique_lock<std::mutex> lock(malloc_mutex_);

    if (!malloc_info.batch_kv_cache_resource) {
        RTP_LLM_LOG_ERROR("BatchKVCacheResource is null");
        return {false, 0};
    }

    if (!malloc_info.complete_token_ids) {
        RTP_LLM_LOG_ERROR("CompleteTokenIds is null");
        return {false, 0};
    }

    if (malloc_info.batch_kv_cache_resource->curBlocksNum() == 0) {
        auto result = initMalloc(malloc_info);
        lock.unlock();
        auto context = std::dynamic_pointer_cast<LoadAsyncContext>(result.async_context);
        if (result.success && context && context->needBackendMatch()) {
            context->startBackendMatch();
        }
        return result;
    } else {
        return incrMalloc(malloc_info);
    }
}

int CoordinatorCacheManager::estimateBatchPeakNeedBlocks(const BatchKVCacheResourcePtr& batch_kv_cache_resource,
                                                         int                            seq_len,
                                                         int                            common_seq_len,
                                                         int                            remaining_tokens,
                                                         int                            reserve_step,
                                                         bool                           enable_reuse_cache,
                                                         int                            target_batch_size,
                                                         LinearCachePolicy              linear_cache_policy,
                                                         const std::string&             pool_tag) const {
    if (!batch_kv_cache_resource || batch_kv_cache_resource->batchSize() == 0) {
        return 0;
    }

    const int current_batch_size = batch_kv_cache_resource->batchSize();
    const int target_width       = std::max(current_batch_size, target_batch_size);
    const int clamped_common_len = std::clamp(common_seq_len, 0, seq_len);
    if (linear_cache_policy == LinearCachePolicy::RECLAIM_COMMITTED
        && !canReclaimLinearHistory(target_width, enable_reuse_cache)) {
        linear_cache_policy = LinearCachePolicy::KEEP_HISTORY;
    }

    if (!pool_tag.empty()) {
        const auto  group_id = groupIdForTag(pool_tag);
        const auto& group    = kv_cache_groups_.at(group_id);
        const bool  replay   = config_.isLinearReplayGroup(static_cast<int>(group_id));
        const bool  group_reuse =
            reuseCacheForGroup(enable_reuse_cache, config_.group(pool_tag).policy.group_type, linear_cache_policy);
        const bool reclaim_history  = !replay && linear_cache_policy == LinearCachePolicy::RECLAIM_COMMITTED;
        const int  group_reserve    = replay ? 0 : reserve_step;
        const int  group_seq_len    = cpEffectiveSeqLenForGroup(cp_slot_mapper_, config_, pool_tag, seq_len);
        const int  group_common_len = cpEffectiveSeqLenForGroup(cp_slot_mapper_, config_, pool_tag, clamped_common_len);
        const int  group_future_seq =
            cpEffectiveSeqLenForGroup(cp_slot_mapper_, config_, pool_tag, seq_len + std::max(remaining_tokens, 0));
        const int extra_tail_blocks =
            writebackExtraTailBlocks(batch_kv_cache_resource->writebackAlignmentTokens(), *group);
        const int group_remaining = std::max(group_future_seq - group_seq_len, 0);
        if (batch_kv_cache_resource->curBlocksNum() == 0) {
            return group->estimateInitialBatchPeakNeedBlocks(group_seq_len,
                                                             group_common_len,
                                                             group_remaining,
                                                             group_reserve,
                                                             group_reuse,
                                                             target_width,
                                                             reclaim_history,
                                                             extra_tail_blocks);
        }
        const auto& resource = batch_kv_cache_resource->cacheResource(0);
        const int   growth   = isMutableLinearReplayGroup(config_, resource, static_cast<int>(group_id)) ?
                                   replayTailNeedBlocks(resource, config_.group(pool_tag), group_future_seq) :
                                   group->estimatePeakNeedBlocks(group_seq_len,
                                                                 resource.blocks(pool_tag),
                                                                 group_remaining,
                                                                 group_reserve,
                                                                 group_reuse,
                                                                 reclaim_history,
                                                                 extra_tail_blocks);
        const int expanded    = target_width - current_batch_size;
        const int tail_copies = expanded > 0 && seq_len % seqSizePerBlock() != 0 ? expanded : 0;
        return target_width * growth + tail_copies;
    }

    // A fresh resource follows initMalloc's two phases. Each group estimates that exact sequence so Linear groups can
    // distinguish the shared common tail from every sequence's private suffix tail.
    if (batch_kv_cache_resource->curBlocksNum() == 0) {
        return estimateInitialBatchPeakNeedBlocks(seq_len,
                                                  clamped_common_len,
                                                  remaining_tokens,
                                                  reserve_step,
                                                  enable_reuse_cache,
                                                  target_width,
                                                  linear_cache_policy,
                                                  batch_kv_cache_resource->writebackAlignmentTokens());
    }

    // Initialized sequences have the same layout, and all subsequent growth is private per sequence.
    const int per_sequence_growth = estimatePeakNeedBlocks(batch_kv_cache_resource->cacheResource(0),
                                                           seq_len,
                                                           remaining_tokens,
                                                           reserve_step,
                                                           enable_reuse_cache,
                                                           linear_cache_policy,
                                                           batch_kv_cache_resource->writebackAlignmentTokens());

    // Full blocks remain shared when the batch expands, but every additional sequence needs a physical copy of the
    // current partial tail before it can diverge.
    const int expanded_sequences = target_width - current_batch_size;
    const int tail_copy_blocks   = expanded_sequences > 0 && seq_len % seqSizePerBlock() != 0 ? expanded_sequences : 0;
    return target_width * per_sequence_growth + tail_copy_blocks;
}

void CoordinatorCacheManager::attachBlockTreeCache(BlockTreeCachePtr block_tree_cache) {
    RTP_LLM_CHECK_WITH_INFO(block_tree_cache != nullptr, "cannot attach a null BlockTreeCache");
    RTP_LLM_CHECK_WITH_INFO(block_tree_cache_ == nullptr, "BlockTreeCache has already been attached");

    block_tree_cache_ = std::move(block_tree_cache);
    for (const auto& group : cacheGroups()) {
        const std::string tag = group->tag();
        group->setRankEvictCallback([cache = block_tree_cache_, tag](size_t need_blocks, size_t dp_rank) {
            const std::optional<size_t> rank_filter =
                cache->tree()->numDpRanks() > 1 ? std::optional<size_t>(dp_rank) : std::nullopt;
            const int freed = cache->evictForGroup(tag, need_blocks, rank_filter);
            return freed > 0 ? static_cast<size_t>(freed) : 0;
        });
    }
}

bool CoordinatorCacheManager::abortPendingLoad(const std::shared_ptr<AsyncContext>& context) {
    return block_tree_cache_ != nullptr && block_tree_cache_->abortPendingLoad(context);
}

bool CoordinatorCacheManager::detachSharedBlocksForRecompute(const BatchKVCacheResourcePtr& resource,
                                                             int                            device_ready_reuse_length) {
    std::lock_guard<std::mutex> lock(malloc_mutex_);
    RTP_LLM_CHECK(resource != nullptr && device_ready_reuse_length >= 0);

    const size_t dp_rank = num_dp_ranks_ > 1 ? inferDpRankFromResource(*resource) : 0;
    const auto groups    = cacheGroups();
    using BlockLocations = std::map<BlockIdxType, std::vector<std::pair<BlockIds*, size_t>>>;
    std::vector<BlockLocations>            block_locations(groups.size());
    std::vector<BlockIndicesType>          allocated_blocks(groups.size());
    block_tree_cache_detail::ScopeRollback rollback([&] {
        for (size_t i = 0; i < groups.size(); ++i) {
            groups[i]->blockPool()->decRef(allocated_blocks[i]);
        }
    });
    for (size_t i = 0; i < groups.size(); ++i) {
        const auto& group     = groups[i];
        const auto& pool      = group->blockPool();
        auto&       locations = block_locations[i];
        const auto& tag       = group->tag();
        const int   local_reuse_length =
            cpEffectiveSeqLenForGroup(cp_slot_mapper_, config_, tag, device_ready_reuse_length);
        const size_t recompute_begin = local_reuse_length / group->seqSizePerBlock();
        for (int batch = 0; batch < resource->batchSize(); ++batch) {
            auto&       ids    = resource->mutableBlockIds(batch, tag);
            const auto& blocks = ids.blocks();
            for (size_t pos = recompute_begin; pos < blocks.size(); ++pos) {
                if (!isNullBlockIdx(blocks[pos])) {
                    locations[blocks[pos]].emplace_back(&ids, pos);
                }
            }
        }
        for (auto it = locations.begin(); it != locations.end();) {
            // Device refCount includes request references and a marker for tree ownership.
            // This also catches failed load targets still held by joined requests.
            if (pool->refCount(it->first) <= it->second.size()) {
                it = locations.erase(it);
            } else {
                ++it;
            }
        }
        if (locations.empty()) {
            continue;
        }
        if (!group->ensureFreeBlocks(locations.size() + reserveBlocksForPoolMetrics(i), dp_rank)) {
            return false;
        }
        auto new_blocks = pool->mallocForRank(locations.size(), dp_rank);
        if (!new_blocks) {
            return false;
        }
        pool->incRef(*new_blocks);
        allocated_blocks[i] = std::move(*new_blocks);
    }
    // Reserve every replacement before changing any table. No copy is needed: all
    // tokens in these blocks will be recomputed from the device-ready prefix.
    for (size_t group_index = 0; group_index < groups.size(); ++group_index) {
        const auto& pool  = groups[group_index]->blockPool();
        size_t      index = 0;
        for (const auto& [old_block, locations] : block_locations[group_index]) {
            const auto new_block = allocated_blocks[group_index][index++];
            for (size_t i = 0; i < locations.size(); ++i) {
                if (i != 0) {
                    pool->incRef(new_block);
                }
                const auto& [ids, pos] = locations[i];
                ids->setAt(pos, new_block);
                pool->decRef(old_block);
            }
        }
    }
    rollback.dismiss();
    return true;
}

uint32_t CoordinatorCacheManager::convertToGlobalLayerId(size_t model_id, int local_layer_id) const {
    if (model_id == 0) {
        // main model: local_layer_id is the global layer id
        if (local_layer_id >= 0 && static_cast<size_t>(local_layer_id) < config_.layer_num) {
            return static_cast<uint32_t>(local_layer_id);
        }
        RTP_LLM_LOG_ERROR("convertToGlobalLayerId: local_layer_id=%d is invalid", local_layer_id);
        return std::numeric_limits<uint32_t>::max();
    }

    if (model_id > config_.mtp_sub_configs.size()) {
        RTP_LLM_LOG_ERROR("convertToGlobalLayerId: model_id=%zu out of range (mtp_sub_configs=%zu)",
                          model_id,
                          config_.mtp_sub_configs.size());
        return std::numeric_limits<uint32_t>::max();
    }

    const auto& sub = config_.mtp_sub_configs[model_id - 1];
    if (!sub) {
        RTP_LLM_LOG_ERROR("convertToGlobalLayerId: mtp_sub_configs[%zu] is null", model_id - 1);
        return std::numeric_limits<uint32_t>::max();
    }
    if (local_layer_id < 0 || static_cast<size_t>(local_layer_id) >= sub->layer_num) {
        RTP_LLM_LOG_ERROR("convertToGlobalLayerId: local_layer_id=%d is invalid", local_layer_id);
        return std::numeric_limits<uint32_t>::max();
    }

    return CacheConfig::mtpGlobalLayerId(
        config_.layer_num, static_cast<int>(model_id - 1), sub->layer_num, local_layer_id);
}

void CoordinatorCacheManager::blockCopy(int src_block_index, int dest_block_index) {
    BlockIdPair copy_mapping{src_block_index, dest_block_index};
    blockBatchCopy(&copy_mapping, &copy_mapping + 1);
}

void CoordinatorCacheManager::blockBatchCopy(const std::vector<BlockIdPair>& copy_mapping) {
    blockBatchCopy(copy_mapping.data(), copy_mapping.data() + copy_mapping.size());
}

void CoordinatorCacheManager::blockBatchCopy(const torch::Tensor& copy_mapping) {
    RTP_LLM_CHECK_WITH_INFO(copy_mapping.device().is_cpu() && copy_mapping.scalar_type() == torch::kInt32
                                && copy_mapping.is_contiguous() && copy_mapping.dim() == 2,
                            "cache block copy mapping must be a contiguous CPU int32 matrix");
    RTP_LLM_CHECK_WITH_INFO(
        copy_mapping.size(1) == 2, "cache block copy mapping must have 2 columns, got %ld", copy_mapping.size(1));
    const auto* begin_ptr = reinterpret_cast<const BlockIdPair*>(copy_mapping.data_ptr());
    blockBatchCopy(begin_ptr, begin_ptr + copy_mapping.size(0));
}

size_t CoordinatorCacheManager::logicalSeqSizePerBlockForCapacity(const std::string& tag) const {
    if (cp_slot_mapper_ && cp_slot_mapper_->isSharded()) {
        return cp_slot_mapper_->logicalSeqSizePerBlock(config_, tag);
    }
    return config_.topology().group(tag).seqSizePerBlock();
}

int CoordinatorCacheManager::deviceCacheMetricTokensPerBlock() const {
    if (cp_slot_mapper_ && cp_slot_mapper_->isSharded()) {
        return cp_slot_mapper_->virtualBlockSize();
    }
    return seqSizePerBlock();
}

std::vector<KVCachePoolCapacity> CoordinatorCacheManager::poolCapacities() const {
    std::vector<KVCachePoolCapacity> result;
    for (size_t id = 0; id < group_block_pools_.size(); ++id) {
        const auto& pool = group_block_pools_[id];
        if (pool) {
            result.push_back({config_.groupTags()[id], pool->availableBlocksNum(), reserveBlocksForPool(id)});
        }
    }
    return result;
}

std::vector<CachePoolMetrics> CoordinatorCacheManager::poolMetrics() const {
    const std::vector<SingleTypeCacheManagerPtr> groups = cacheGroups();
    std::unordered_set<const IBlockPool*>        reported_pools;
    std::vector<CachePoolMetrics>                metrics_list;
    metrics_list.reserve(groups.size());
    for (const SingleTypeCacheManagerPtr& group : groups) {
        if (group == nullptr || group->blockPool() == nullptr) {
            continue;
        }
        const DeviceBlockPoolPtr                                               pool = group->blockPool();
        const std::pair<std::unordered_set<const IBlockPool*>::iterator, bool> insert_result =
            reported_pools.insert(pool.get());
        if (!insert_result.second) {
            continue;
        }

        const size_t               pool_index = groupIdForTag(group->tag());
        CachePoolMetrics           metrics_data;
        metrics_data.pool_index                  = pool_index;
        metrics_data.pool_name                   = pool->poolName();
        metrics_data.block_size_bytes            = pool->blockSizeBytes();
        metrics_data.total_blocks                = pool->totalBlocksNum();
        metrics_data.free_blocks                 = pool->freeBlocksNum();
        metrics_data.used_blocks                 = metrics_data.total_blocks - metrics_data.free_blocks;
        metrics_data.active_blocks               = pool->activeBlocksNum();
        metrics_data.available_blocks            = pool->availableBlocksNum();
        metrics_data.reserve_blocks              = reserveBlocksForPoolMetrics(pool_index);
        metrics_data.request_ref_blocks          = pool->referencedBlocksNum();
        metrics_data.remote_connector_ref_blocks = pool->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR);
        metrics_data.pd_connector_ref_blocks     = pool->referencedBlocksNum(DeviceBlockRefType::PD_CONNECTOR);
        metrics_data.block_cache_ref_blocks      = pool->referencedBlocksNum(BlockTreeRefType::CACHE);
        metrics_data.load_ref_blocks             = pool->referencedBlocksNum(BlockTreeRefType::LOAD);
        metrics_data.eviction_ref_blocks         = pool->referencedBlocksNum(BlockTreeRefType::EVICT);
        metrics_data.frozen_ref_blocks           = pool->referencedBlocksNum(BlockTreeRefType::FROZEN);
        metrics_data.used_ratio =
            metrics_data.total_blocks == 0 ?
                0.0f :
                static_cast<float>(100.0 * (metrics_data.total_blocks - metrics_data.available_blocks)
                                   / static_cast<double>(metrics_data.total_blocks));
        metrics_list.push_back(std::move(metrics_data));
    }
    return metrics_list;
}

bool CoordinatorCacheManager::cpCompactSwaGroup(const std::string&                   tag,
                                                const std::shared_ptr<CPSlotMapper>& mapper) const {
    return mapper && mapper->isSharded() && mapper->compactLastRankGroup(config_, tag);
}

size_t CoordinatorCacheManager::loadTargetPosition(size_t                               path_index,
                                                   const std::string&                   tag,
                                                   const std::shared_ptr<CPSlotMapper>& mapper,
                                                   int                                  cp_scale) const {
    const CacheGroupType type = config_.topology().group(tag).policy.group_type;
    return type == CacheGroupType::LINEAR || (type == CacheGroupType::SWA && !cpCompactSwaGroup(tag, mapper)) ?
               (path_index + 1) * static_cast<size_t>(cp_scale) - 1 :
               path_index;
}

std::shared_ptr<LoadAsyncContext>
CoordinatorCacheManager::prepareKVCache(const CacheKeysType&                 cache_keys,
                                        BatchKVCacheResource&                kv_resource,
                                        const std::shared_ptr<CPSlotMapper>& cp_mapper,
                                        PreparedKVCache&                     prepared,
                                        const std::function<bool(size_t)>&   valid_prefix,
                                        bool                                 enable_storage_backend,
                                        std::optional<int64_t>               request_id,
                                        bool                                 skip_linear,
                                        size_t                               dp_rank) {
    if (!block_tree_cache_ || cache_keys.empty()) {
        return nullptr;
    }
    const int            cp_scale = (cp_mapper && cp_mapper->isSharded()) ? cp_mapper->cpSize() : 1;
    BlockTreeMatchResult match_result =
        block_tree_cache_->match(cache_keys, valid_prefix, enable_storage_backend, request_id, skip_linear, dp_rank);
    prepared.reuse_accounting = std::move(match_result.reuse_accounting);
    std::shared_ptr<LoadAsyncContext> load_context = std::move(match_result.async_context);
    prepared.matched_device_blocks                 = match_result.matched_device_blocks;
    prepared.total_logical_blocks =
        load_context ? load_context->localMatchedBlocks() : match_result.matched_device_blocks;
    const auto& group_sets = block_tree_cache_->groupSets();
    if (prepared.total_logical_blocks > 0) {
        for (const auto& group_set : group_sets) {
            for (const auto& tag : group_set->groupTags()) {
                const size_t reuse_size =
                    loadTargetPosition(prepared.total_logical_blocks - 1, tag, cp_mapper, cp_scale) + 1;
                kv_resource.mutableBlockIds(0, tag).assign(BlockIndicesType(reuse_size, NULL_BLOCK_IDX));
            }
        }
    }

    const auto set_group_set_blocks = [&](size_t group_set_id, size_t path_index, const BlockIndicesType& blocks) {
        const auto& group_tags = group_sets[group_set_id]->groupTags();
        for (size_t member_group_id = 0; member_group_id < group_tags.size(); ++member_group_id) {
            const size_t group_id = groupIdForTag(group_tags[member_group_id]);
            const size_t target_position =
                loadTargetPosition(path_index, group_tags[member_group_id], cp_mapper, cp_scale);
            kv_resource.mutableBlockIds(0, group_tags[member_group_id]).setAt(target_position, blocks[member_group_id]);
            prepared.referenced_blocks[group_id].push_back(blocks[member_group_id]);
        }
    };

    for (const auto& resource : match_result.matched_device_resources) {
        const size_t canonical_start = match_result.matched_device_blocks - resource.node_blocks.size();
        for (size_t i = 0; i < resource.node_blocks.size(); ++i) {
            set_group_set_blocks(resource.group_set_id, canonical_start + i, resource.node_blocks[i].second);
        }
    }

    if (load_context != nullptr) {
        for (size_t desc_index = 0; desc_index < load_context->loadDescs().size(); ++desc_index) {
            const auto& desc = load_context->loadDescs()[desc_index];
            if (desc.source_tier == Tier::DEVICE) {
                set_group_set_blocks(desc.group_set_id, desc.path_index, desc.source_blocks);
            } else if (load_context->joinedLoads()[desc_index]) {
                set_group_set_blocks(desc.group_set_id, desc.path_index, desc.target_blocks);
            }
        }
    }

    for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
        const auto& tag = config_.groupTags()[static_cast<size_t>(group_id)];
        prepared.original_sizes.push_back(kv_resource.blocksNum(0, tag));
    }
    return load_context;
}

MallocResult CoordinatorCacheManager::initMallocForCommonLen(const MallocInfo& malloc_info) {
    auto&       kv_resource       = malloc_info.batch_kv_cache_resource;
    const int   seq_len           = malloc_info.complete_token_ids->seqLength();
    const auto& cp_mapper         = cp_slot_mapper_;
    const int   reuse_unit_tokens = cp_mapper ? cp_mapper->reuseBlockTokens(config_) : seqSizePerBlock();

    const CacheKeysType& cache_keys         = kv_resource->cacheKeys(0);
    int64_t              match_cost_time_us = 0;
    int64_t              match_end_time_us  = 0;
    PreparedKVCache      prepared;
    bool                 load_attempted = false;
    prepared.referenced_blocks.resize(kv_cache_groups_.size());
    std::shared_ptr<LoadAsyncContext> load_context;

    if (malloc_info.enable_cache_lookup) {
        CacheKeysType match_keys = cpCanonicalCacheKeys(cp_mapper, cache_keys);
        const size_t  max_keys   = static_cast<size_t>(config_.maxPrefixReuseTokens(seq_len))
                                / static_cast<size_t>(std::max(1, reuse_unit_tokens));
        match_keys.resize(std::min(match_keys.size(), max_keys));
        while (!match_keys.empty()
               && !malloc_info.complete_token_ids->isValidReuseLength(
                   static_cast<int>(match_keys.size()) * reuse_unit_tokens, config_.cache_min_replay_tokens)) {
            match_keys.pop_back();
        }
        const size_t dp_rank = num_dp_ranks_ > 1 ? static_cast<size_t>(std::max(0, malloc_info.dp_rank)) : 0;
        const int64_t begin_us = currentTimeUs();
        load_context           = prepareKVCache(
            match_keys,
            *kv_resource,
            cp_mapper,
            prepared,
            [tokens = malloc_info.complete_token_ids, reuse_unit_tokens](size_t count) {
                return tokens->isValidReuseLength(static_cast<int>(count) * reuse_unit_tokens);
            },
            malloc_info.enable_storage_backend,
            malloc_info.request_id,
            malloc_info.pd_decode_linear_tail_only,
            dp_rank);
        match_end_time_us  = currentTimeUs();
        match_cost_time_us = match_end_time_us - begin_us;
        load_attempted     = load_context != nullptr;
        kv_resource->cacheResource(0).setDeviceReuseBlockNum(prepared.matched_device_blocks);
    }

    const auto rollback = [&]() -> MallocResult {
        load_attempted = load_attempted || load_context != nullptr;
        if (load_context != nullptr) {
            load_context->abortPending();
        }
        load_context.reset();
        rollbackInitMalloc(*kv_resource, prepared.referenced_blocks, prepared.original_sizes);
        MallocResult result{false, 0};
        result.match_cost_time_us = match_cost_time_us;
        result.match_end_time_us  = match_end_time_us;
        result.load_attempted     = load_attempted;
        if (prepared.materialize_status != MallocStatus::NONE) {
            result.status = prepared.materialize_status;
        }
        return result;
    };

    if (load_context && load_context->needBackendMatch()) {
        auto deferred_prepared = std::make_shared<PreparedKVCache>(std::move(prepared));
        // Keeping shared_from_this() in the context can destroy this allocator
        // and its task pool on that pool's own settlement worker. Destruction
        // instead drains the active load callbacks before releasing members.
        load_context->setMatchCallback(
            [this, malloc_info, deferred_prepared](LoadAsyncContext& context, size_t matched_blocks) mutable {
                auto       invocation_prepared = std::move(deferred_prepared);
                const bool success = finishDeferredMalloc(malloc_info, *invocation_prepared, context, matched_blocks);
                return LoadMatchResult{success, invocation_prepared->materialize_status};
            });
        MallocResult result{true,
                            static_cast<int>(deferred_prepared->matched_device_blocks) * reuse_unit_tokens,
                            match_cost_time_us,
                            load_context};
        result.match_end_time_us = match_end_time_us;
        result.load_attempted    = load_attempted;
        result.dp_rank           = malloc_info.dp_rank;
        result.reuse_accounting  = std::move(deferred_prepared->reuse_accounting);
        return result;
    }

    if (!materializeInitialBlocks(malloc_info, prepared, load_context.get(), prepared.total_logical_blocks)) {
        return rollback();
    }
    MallocResult result{
        true, static_cast<int>(prepared.matched_device_blocks) * reuse_unit_tokens, match_cost_time_us, load_context};
    result.match_end_time_us = match_end_time_us;
    result.load_attempted    = load_attempted;
    result.dp_rank           = malloc_info.dp_rank;
    result.reuse_accounting  = std::move(prepared.reuse_accounting);
    return result;
}

bool CoordinatorCacheManager::materializeInitialBlocks(const MallocInfo& malloc_info,
                                                       PreparedKVCache&  prepared,
                                                       LoadAsyncContext* context,
                                                       size_t            matched_blocks) {
    auto&       kv_resource = *malloc_info.batch_kv_cache_resource;
    size_t      dp_rank     = 0;
    if (num_dp_ranks_ > 1) {
        RTP_LLM_CHECK_WITH_INFO(malloc_info.dp_rank >= 0 && static_cast<size_t>(malloc_info.dp_rank) < num_dp_ranks_,
                                "materializeInitialBlocks requires concrete dp_rank, got %d",
                                malloc_info.dp_rank);
        dp_rank = static_cast<size_t>(malloc_info.dp_rank);
    }
    const auto& cp_mapper   = cp_slot_mapper_;
    const int   cp_scale    = cp_mapper && cp_mapper->isSharded() ? cp_mapper->cpSize() : 1;
    prepared.required_positions.assign(kv_cache_groups_.size(), {});

    if (matched_blocks > 0) {
        for (const GroupSetPtr& group_set : block_tree_cache_->groupSets()) {
            for (const auto& tag : group_set->groupTags()) {
                kv_resource.mutableBlockIds(0, tag).resize(
                    loadTargetPosition(matched_blocks - 1, tag, cp_mapper, cp_scale) + 1);
            }
        }
    }
    auto add_target = [&](size_t path, size_t group_id, const std::string& tag) {
        prepared.required_positions[group_id].insert(loadTargetPosition(path, tag, cp_mapper, cp_scale));
    };
    if (context != nullptr) {
        for (size_t i = 0; i < context->loadDescs().size(); ++i) {
            const auto& desc = context->loadDescs()[i];
            if (malloc_info.pd_decode_linear_tail_only
                && block_tree_cache_->groupSets()[desc.group_set_id]->groupType() == CacheGroupType::LINEAR) {
                continue;
            }
            if (desc.source_tier != Tier::DEVICE && !context->joinedLoads()[i]) {
                for (const auto& tag : block_tree_cache_->groupSets()[desc.group_set_id]->groupTags()) {
                    const size_t group_id = groupIdForTag(tag);
                    add_target(desc.path_index, group_id, tag);
                }
            }
        }
        const auto& backend_handles = context->backendHandles();
        for (size_t key_index = 0; key_index < backend_handles.size(); ++key_index) {
            for (const StorageBlockHandle& handle : backend_handles[key_index]) {
                if (skipLinearForRequest(malloc_info, config_, handle.tag)) {
                    continue;
                }
                add_target(key_index, groupIdForTag(handle.tag), handle.tag);
            }
        }
    }

    // Tail-only matching loads no Linear state: its NULL prefix still includes
    // active tails awaiting P->D allocation, rather than retired checkpoints.
    if (config_.enable_linear_cache_reclaim && !malloc_info.pd_decode_linear_tail_only && cp_scale == 1
        && matched_blocks > 0) {
        for (size_t i = 0; i < kv_cache_groups_.size(); ++i) {
            const auto& group = kv_cache_groups_[i];
            auto&       ids   = kv_resource.mutableBlockIds(0, group->tag());
            if (group->policy().group_type != CacheGroupType::LINEAR) {
                continue;
            }
            size_t end = std::min(ids.blocksNum(), matched_blocks);
            // Matched prefixes restore only their tail. Earlier null slots are
            // intentionally absent, and must not be charged or allocated again.
            // Keep every explicit lower-tier load destination and existing ref.
            for (size_t pos = 0; pos < end; ++pos) {
                if (!isNullBlockIdx(ids.blocks()[pos]) || prepared.required_positions[i].count(pos)) {
                    end = pos;
                    break;
                }
            }
            ids.setReclaimedPrefixBlocks(end);
        }
    }
    const int seq_len        = malloc_info.complete_token_ids->seqLength();
    const int common_seq_len = std::min(malloc_info.complete_token_ids->commonSeqLength(), seq_len);
    for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
        const auto& tag              = config_.groupTags()[static_cast<size_t>(group_id)];
        const auto& group            = *kv_cache_groups_[static_cast<size_t>(group_id)];
        const int   group_common_seq = cpEffectiveSeqLenForGroup(cp_mapper, config_, tag, common_seq_len);
        const auto  common_slots     = static_cast<size_t>(group.needBlocksNum(group_common_seq, 0));
        const int   group_reserve =
            config_.isLinearReplayGroup(group_id) ? 0 : malloc_info.complete_token_ids->getReserveStep();
        for (const size_t pos : chunkRequiredPositions(malloc_info, group, group_reserve)) {
            if (pos < common_slots) {
                prepared.required_positions[static_cast<size_t>(group_id)].insert(pos);
            }
        }
    }
    prepared.materialize_status =
        evaluatePreparedInitCapacity(malloc_info, reserveBlocksNum(), prepared, context != nullptr);
    if (prepared.materialize_status != MallocStatus::NONE) {
        return false;
    }
    for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
        const auto&         tag       = config_.groupTags()[static_cast<size_t>(group_id)];
        auto&               block_ids = kv_resource.mutableBlockIds(0, tag);
        std::vector<size_t> backfilled_positions;
        if (!kv_cache_groups_[static_cast<size_t>(group_id)]->malloc(
                block_ids,
                cpEffectiveSeqLenForGroup(cp_mapper, config_, tag, common_seq_len),
                reuseEnabledForGroup(malloc_info, config_, tag),
                0,
                &backfilled_positions,
                prepared.required_positions[static_cast<size_t>(group_id)],
                dp_rank)) {
            return false;
        }
        const auto& blocks = block_ids.blocks();
        for (const size_t position : backfilled_positions) {
            prepared.referenced_blocks[static_cast<size_t>(group_id)].push_back(blocks[position]);
        }
    }

    auto target_blocks = [&](size_t path, size_t group_set_id) {
        BlockIndicesType blocks;
        for (const auto& tag : block_tree_cache_->groupSets()[group_set_id]->groupTags()) {
            blocks.push_back(kv_resource.blocks(0, tag)[loadTargetPosition(path, tag, cp_mapper, cp_scale)]);
        }
        return blocks;
    };
    if (context != nullptr) {
        for (size_t i = 0; i < context->loadDescs().size(); ++i) {
            const auto& desc = context->loadDescs()[i];
            if (malloc_info.pd_decode_linear_tail_only
                && block_tree_cache_->groupSets()[desc.group_set_id]->groupType() == CacheGroupType::LINEAR) {
                continue;
            }
            if (!context->joinedLoads()[i]) {
                context->setTargetBlocks(i, target_blocks(desc.path_index, desc.group_set_id));
            }
        }
        const auto& backend_handles = context->backendHandles();
        for (size_t key_index = 0; key_index < backend_handles.size(); ++key_index) {
            for (size_t handle_index = 0; handle_index < backend_handles[key_index].size(); ++handle_index) {
                const auto& handle = backend_handles[key_index][handle_index];
                if (skipLinearForRequest(malloc_info, config_, handle.tag)) {
                    continue;
                }
                context->setBackendTargetBlock(
                    key_index,
                    handle_index,
                    kv_resource.blocks(0, handle.tag)[loadTargetPosition(key_index, handle.tag, cp_mapper, cp_scale)]);
            }
        }
    }
    for (int batch = 1; batch < kv_resource.batchSize(); ++batch) {
        for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
            const auto& tag = config_.groupTags()[static_cast<size_t>(group_id)];
            kv_cache_groups_[static_cast<size_t>(group_id)]->reference(kv_resource.mutableBlockIds(batch, tag),
                                                                       kv_resource.blocks(0, tag));
            kv_resource.mutableBlockIds(batch, tag)
                .setReclaimedPrefixBlocks(kv_resource.cacheResource(0).blockIds(tag).reclaimedPrefixBlocks());
        }
    }
    return true;
}

bool CoordinatorCacheManager::finishDeferredMalloc(const MallocInfo& malloc_info,
                                                   PreparedKVCache&  prepared,
                                                   LoadAsyncContext& context,
                                                   size_t            matched_blocks) {
    if (num_dp_ranks_ > 1) {
        RTP_LLM_CHECK_WITH_INFO(malloc_info.dp_rank >= 0 && static_cast<size_t>(malloc_info.dp_rank) < num_dp_ranks_,
                                "finishDeferredMalloc requires concrete dp_rank, got %d",
                                malloc_info.dp_rank);
    }
    std::lock_guard<std::mutex> lock(malloc_mutex_);
    bool                        success = materializeInitialBlocks(malloc_info, prepared, &context, matched_blocks);
    if (success) {
        auto prefill_info                         = malloc_info;
        prefill_info.enable_remove_skipped_blocks = false;
        const auto incr_result                    = incrMalloc(prefill_info);
        success                = incr_result.success;
        if (!success) {
            prepared.materialize_status = incr_result.status;
        }
    }
    success = success && context.commit();
    if (!success) {
        if (prepared.materialize_status == MallocStatus::NONE) {
            prepared.materialize_status = MallocStatus::INTERNAL_ERROR;
        }
        free(FreeInfo{malloc_info.batch_kv_cache_resource, malloc_info.complete_token_ids});
        return false;
    }
    return true;
}

MallocResult CoordinatorCacheManager::incrMalloc(const MallocInfo& malloc_info) {
    auto&       kv_resource  = malloc_info.batch_kv_cache_resource;
    size_t      dp_rank      = 0;
    if (num_dp_ranks_ > 1) {
        dp_rank = malloc_info.dp_rank >= 0 ? static_cast<size_t>(malloc_info.dp_rank) :
                                             inferDpRankFromResource(*kv_resource);
        RTP_LLM_CHECK_WITH_INFO(dp_rank < num_dp_ranks_, "incrMalloc invalid dp_rank=%zu", dp_rank);
    }
    const auto& cp_mapper    = cp_slot_mapper_;
    const int   batch_size   = kv_resource->batchSize();
    const int   raw_seq_len  = malloc_info.incrSeqLen();
    // Stream callers hold their mutex through malloc, including host-commit reads.
    const int   committed_seq_len = malloc_info.complete_token_ids->seqLength();
    const int   reserve_step = malloc_info.complete_token_ids->getReserveStep();

    std::vector<std::vector<size_t>>              original_sizes(static_cast<size_t>(batch_size));
    std::vector<std::vector<std::vector<size_t>>> backfilled_positions(static_cast<size_t>(batch_size));
    for (int b = 0; b < batch_size; ++b) {
        original_sizes[static_cast<size_t>(b)].resize(kv_cache_groups_.size());
        backfilled_positions[static_cast<size_t>(b)].resize(kv_cache_groups_.size());
        for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
            const auto& tag = config_.groupTags()[static_cast<size_t>(group_id)];
            original_sizes[static_cast<size_t>(b)][static_cast<size_t>(group_id)] = kv_resource->blocksNum(b, tag);
        }
    }

    bool all_success        = true;
    int  failed_batch       = -1;
    int  failed_group       = -1;
    int  failed_need_blocks = -1;
    for (int b = 0; b < batch_size; ++b) {
        for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
            const auto& tag              = config_.groupTags()[static_cast<size_t>(group_id)];
            auto&       block_ids        = kv_resource->mutableBlockIds(b, tag);
            const int   group_seq_len    = cpEffectiveSeqLenForGroup(cp_mapper, config_, tag, raw_seq_len);
            auto&       filled_positions = backfilled_positions[static_cast<size_t>(b)][static_cast<size_t>(group_id)];
            auto&       group              = kv_cache_groups_[static_cast<size_t>(group_id)];
            const bool  reuse              = reuseEnabledForGroup(malloc_info, config_, tag);
            const bool  replay_reservation = config_.isLinearReplayGroup(group_id) && malloc_info.preserve_inflight;
            // Async replay already reserves its complete next-step upper bound.
            // Synchronous/fallback draft execution still needs proposal states.
            const int  group_reserve = replay_reservation ? 0 : reserve_step;
            const bool replay_mutable =
                isMutableLinearReplayGroup(config_, kv_resource->cacheResource(b), group_id);
            auto required_positions = chunkCachePositions(malloc_info, config_.group(tag), group_reserve);
            if (malloc_info.preserve_inflight) {
                const size_t end = static_cast<size_t>(group->needBlocksNum(group_seq_len, 0, group_reserve));
                const size_t begin =
                    replay_mutable ? kv_resource->cacheResource(b).linearReplayActiveBegin(tag, block_ids.blocksNum()) :
                                     block_ids.blocksNum();
                // Acceptance can land anywhere below the bound, so sparse
                // groups must also materialize the intervening new slots.
                for (size_t position = begin; position < end; ++position) {
                    required_positions.insert(position);
                }
            }
            // Decode reserves proposal slots even while earlier pages are in flight.
            bool allocated;
            if (malloc_info.enable_remove_skipped_blocks && !replay_reservation) {
                allocated = group->mallocForDecode(block_ids,
                                                   group_seq_len,
                                                   reuse,
                                                   group_reserve,
                                                   &filled_positions,
                                                   required_positions,
                                                   dp_rank);
            } else {
                allocated = group->malloc(block_ids,
                                          group_seq_len,
                                          reuse && !replay_mutable,
                                          group_reserve,
                                          &filled_positions,
                                          required_positions,
                                          dp_rank);
            }
            if (!allocated) {
                all_success  = false;
                failed_batch = b;
                failed_group = group_id;
                break;
            }
        }
        if (!all_success) {
            break;
        }
    }

    if (all_success) {
        if (!malloc_info.enable_remove_skipped_blocks) {
            return {true, 0};
        }
        for (int b = 0; b < batch_size; ++b) {
            for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
                const auto& tag = config_.groupTags()[static_cast<size_t>(group_id)];
                auto&       blocks  = kv_resource->mutableBlockIds(b, tag);
                auto&       manager = kv_cache_groups_[static_cast<size_t>(group_id)];
                const int   group_seq_len =
                    cpEffectiveSeqLenForGroup(cp_mapper, config_, tag, std::max(0, committed_seq_len));
                const int group_reserve =
                    config_.isLinearReplayGroup(group_id) && malloc_info.preserve_inflight ? 0 : reserve_step;
                const int base_slots = manager->needBlocksNum(group_seq_len, 0, group_reserve);
                // The table can still contain an earlier reservation even on
                // the ordinary path. Keep its suffix without moving the GC frontier.
                const int future_slots = std::max(0, static_cast<int>(blocks.blocksNum()) - base_slots);
                const int extra_tail_blocks = writebackExtraTailBlocks(kv_resource->writebackAlignmentTokens(), *manager);
                if (skipLinearForRequest(malloc_info, config_, tag)) {
                    // A PD handoff owns only the decode tail and its live reservations.
                    manager->releaseRequestStateToDecodeTail(blocks, group_reserve + future_slots, extra_tail_blocks);
                } else if (config_.isLegacyLinearGroup(group_id)
                           && malloc_info.linear_cache_policy == LinearCachePolicy::RECLAIM_COMMITTED
                           && malloc_info.enable_cache_lookup
                           && config_.reuse_cache_tail_blocks == std::numeric_limits<int>::max()) {
                    // A cache-lookup request with an unbounded reuse tail keeps
                    // its whole linear prefill as reusable cache content only
                    // when it owns the committed-watermark retirement path
                    // (RECLAIM_COMMITTED): the decode path must not free it
                    // because history retirement belongs to that path instead.
                    // Every other request folds to the retained decode tail
                    // exactly like base, otherwise its history would have no
                    // release path at all and would pin the linear pool for
                    // the request's whole lifetime.
                    continue;
                } else {
                    manager->removeSkippedBlocks(
                        blocks, reuseEnabledForGroup(malloc_info, config_, tag), group_reserve + future_slots, extra_tail_blocks);
                }
                if (malloc_info.preserve_inflight
                    && isMutableLinearReplayGroup(config_, kv_resource->cacheResource(b), group_id)) {
                    kv_resource->cacheResource(b).setLinearReplayActiveBegin(
                        tag, base_slots > 2 ? static_cast<size_t>(base_slots - 2) : 0);
                }
            }
        }
        return {true, 0};
    }

    // Emit the pool snapshot before rolling back: once the partially allocated
    // blocks go back to the pools, available_blocks no longer reflects the state
    // that caused the failure.
    logMallocFailure(malloc_info, "incremental_group_malloc", failed_batch, failed_group, true, failed_need_blocks);

    for (int b = 0; b <= failed_batch && b < batch_size; ++b) {
        for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
            const auto& tag              = config_.groupTags()[static_cast<size_t>(group_id)];
            auto&       block_ids        = kv_resource->mutableBlockIds(b, tag);
            const auto  original_size    = original_sizes[static_cast<size_t>(b)][static_cast<size_t>(group_id)];
            const auto& filled_positions = backfilled_positions[static_cast<size_t>(b)][static_cast<size_t>(group_id)];
            const auto& blocks           = block_ids.blocks();
            BlockIndicesType blocks_to_free;
            blocks_to_free.reserve(filled_positions.size() + blocks.size() - std::min(original_size, blocks.size()));
            for (size_t pos : filled_positions) {
                RTP_LLM_CHECK_WITH_INFO(pos < original_size && pos < blocks.size(),
                                        "invalid hybrid rollback backfill position=%zu original_size=%zu size=%zu",
                                        pos,
                                        original_size,
                                        blocks.size());
                blocks_to_free.push_back(blocks[pos]);
            }
            const size_t suffix_begin = std::min(original_size, blocks.size());
            blocks_to_free.insert(blocks_to_free.end(), blocks.begin() + suffix_begin, blocks.end());
            kv_cache_groups_[static_cast<size_t>(group_id)]->unreference(blocks_to_free);
            for (size_t pos : filled_positions) {
                block_ids.setAt(pos, NULL_BLOCK_IDX);
            }
            block_ids.resize(original_size);
        }
    }
    RTP_LLM_LOG_WARNING("Hybrid incrMalloc failed at batch=%d group=%d", failed_batch, failed_group);
    return {false, 0};
}

void CoordinatorCacheManager::free(const FreeInfo& free_info) {
    auto& kv_cache_resource = free_info.batch_kv_cache_resource;
    if (kv_cache_resource->curBlocksNum() == 0) {
        return;
    }

    const auto& group_tags = config_.groupTags();
    RTP_LLM_CHECK_WITH_INFO(kv_cache_groups_.size() == group_tags.size(),
                            "cache allocator group count mismatch: allocators=%zu topology=%zu",
                            kv_cache_groups_.size(),
                            group_tags.size());
    std::vector<std::vector<const BlockIndicesType*>> blocks_by_batch;
    blocks_by_batch.reserve(static_cast<size_t>(kv_cache_resource->batchSize()));
    for (int batch_id = 0; batch_id < kv_cache_resource->batchSize(); ++batch_id) {
        const auto& resource = kv_cache_resource->cacheResource(batch_id);
        resource.groupBlockIds().validate();
        RTP_LLM_CHECK_WITH_INFO(resource.groupNums() == static_cast<int>(group_tags.size()),
                                "cache resource group count mismatch: batch=%d resource=%d topology=%zu",
                                batch_id,
                                resource.groupNums(),
                                group_tags.size());
        auto& blocks_by_group = blocks_by_batch.emplace_back();
        blocks_by_group.reserve(group_tags.size());
        for (const auto& tag : group_tags) {
            blocks_by_group.push_back(&resource.blocks(tag));
        }
    }

    if (group_tags.size() == 1 && config_.group(group_tags.front()).policy.group_type == CacheGroupType::FULL) {
        // Release all beam ownership in one pool transaction, preserving other
        // requests and tree/transfer holds. The callback runs outside the pool lock.
        std::unordered_map<BlockIdxType, int> counts;
        counts.reserve(kv_cache_resource->curBlocksNum() + kv_cache_resource->batchSize());
        for (const auto& blocks_by_group : blocks_by_batch) {
            for (const auto block : *blocks_by_group.front()) {
                if (!isNullBlockIdx(block)) {
                    auto& count = counts[block];
                    RTP_LLM_CHECK(count < std::numeric_limits<int>::max());
                    ++count;
                }
            }
        }
        std::vector<DeviceBlockPool::RequestReferenceUpdate> updates;
        updates.reserve(counts.size());
        for (const auto& [block, count] : counts) {
            updates.push_back({block, count, 0});
        }
        BlockIndicesType replacements;
        int              required_free_blocks = 0;
        const bool       released =
            group_block_pools_.front()->tryReplaceRequestReferences(updates, 0, replacements, required_free_blocks);
        RTP_LLM_CHECK_WITH_INFO(released, "releasing request references must not require free capacity");
        kv_cache_resource->clearBlocks();
        return;
    }
    for (const auto& blocks_by_group : blocks_by_batch) {
        for (size_t group_id = 0; group_id < group_tags.size(); ++group_id) {
            kv_cache_groups_[group_id]->unreference(*blocks_by_group[group_id]);
        }
    }
    kv_cache_resource->clearBlocks();
}

bool CoordinatorCacheManager::canReclaimLinearHistory(int batch_size, bool reuse_cache) const {
    return config_.enable_linear_cache_reclaim && batch_size == 1 && !(cp_slot_mapper_ && cp_slot_mapper_->isSharded())
           && (!reuse_cache || (block_tree_cache_ && block_tree_cache_->isDeviceCacheEnabled()));
}

void CoordinatorCacheManager::reclaimLinearHistory(const BatchKVCacheResourcePtr& resource,
                                                   int                            committed_tokens,
                                                   bool                           reuse_cache) {
    if (!resource || committed_tokens <= 0 || !canReclaimLinearHistory(resource->batchSize(), reuse_cache)) {
        return;
    }
    // Use the same ordering as allocation and prefix lookup. Admission must not
    // observe the interval between publication and dropping request references.
    std::lock_guard<std::mutex> lock(malloc_mutex_);
    std::vector<size_t> ends;
    size_t              publish_end = 0;
    bool                advanced    = false;
    const auto&         keys        = resource->cacheKeys(0);
    for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
        // Replay owns the retirement and publication of its LINEAR checkpoints.
        if (config_.isLinearReplayGroup(group_id)) {
            ends.push_back(0);
            continue;
        }
        const auto& group = kv_cache_groups_[static_cast<size_t>(group_id)];
        const auto& ids = resource->cacheResource(0).blockIds(group->tag());
        size_t      end = std::min(group->historyReclaimEnd(committed_tokens), ids.blocksNum());
        if (reuse_cache) {
            end = std::min(end, keys.size());
        }
        ends.push_back(end);
        publish_end = std::max(publish_end, end);
        advanced |= end > ids.reclaimedPrefixBlocks();
    }
    if (!advanced) {
        return;
    }
    if (reuse_cache && publish_end > 0) {
        auto snapshot = std::make_shared<BatchKVCacheResource>();
        snapshot->resetBatchSize(1);
        snapshot->initGroups(config_.topologyPtr());
        snapshot->setBatchCacheKeys(0, CacheKeysType(keys.begin(), keys.begin() + publish_end));
        for (size_t i = 0; i < kv_cache_groups_.size(); ++i) {
            const auto& group  = kv_cache_groups_[i];
            const auto& source = resource->blocks(0, group->tag());
            // FULL data is immutable; only retired LINEAR states may be
            // published. Other bounded state groups retain their own lifecycle.
            const size_t count =
                group->policy().group_type == CacheGroupType::FULL ? std::min(publish_end, source.size()) : ends[i];
            snapshot->mutableBlockIds(0, group->tag()).assign(BlockIndicesType(source.begin(), source.begin() + count));
        }
        size_t resident_prefix = 0;
        insertIntoCache(InsertInfo{snapshot, nullptr, false, Tier::DEVICE}, resident_prefix);
        // DEVICE insertion synchronously establishes tree ownership. Publication
        // is best effort (a busy/duplicate entry can reject it), as with eviction.
    }
    for (size_t i = 0; i < kv_cache_groups_.size(); ++i) {
        if (ends[i] > 0) {
            kv_cache_groups_[i]->reclaimHistory(resource->mutableBlockIds(0, kv_cache_groups_[i]->tag()), ends[i]);
        }
    }
}

void CoordinatorCacheManager::insertIntoCache(const InsertInfo& insert_info, size_t& resident_prefix_length) {
    resident_prefix_length  = 0;
    auto& kv_cache_resource = insert_info.batch_kv_cache_resource;
    RTP_LLM_CHECK(kv_cache_resource != nullptr);
    if (!block_tree_cache_) {
        return;
    }

    const auto& cp_mapper = cp_slot_mapper_;
    const bool  cp_active = cp_mapper && cp_mapper->isSharded();
    // Preserve the single-group publication contract: only batch zero becomes
    // reusable. Multi-group requests retain their per-batch publication semantics.
    const int batch_size =
        config_.groupNums() == 1 ? std::min(1, kv_cache_resource->batchSize()) : kv_cache_resource->batchSize();

    for (int batch_id = 0; batch_id < batch_size; ++batch_id) {
        const auto& full_keys = kv_cache_resource->cacheKeys(batch_id);
        if (full_keys.empty()) {
            continue;
        }
        CacheKeysType insert_keys = cp_active ? cpCanonicalCacheKeys(cp_mapper, full_keys) : full_keys;
        if (insert_keys.empty()) {
            continue;
        }
        const auto&                                group_sets = block_tree_cache_->groupSets();
        std::vector<std::vector<GroupSetResource>> resources(insert_keys.size(),
                                                             std::vector<GroupSetResource>(group_sets.size()));
        bool                                       mapping_valid = true;
        for (size_t group_set_id = 0; group_set_id < group_sets.size(); ++group_set_id) {
            const auto& group_set = group_sets[group_set_id];
            if (!group_set || group_set->groupSetId() != group_set_id || group_set->groupTags().empty()
                || group_set->groupTags().size() != group_set->devicePools().size()) {
                mapping_valid = false;
                break;
            }
            for (auto& per_key_resources : resources) {
                per_key_resources[group_set_id].device_blocks.assign(group_set->devicePools().size(), NULL_BLOCK_IDX);
            }
            for (size_t member_group_id = 0; member_group_id < group_set->groupTags().size(); ++member_group_id) {
                const auto& tag      = group_set->groupTags()[member_group_id];
                const int   group_id = static_cast<int>(groupIdForTag(tag));
                if (insert_info.pd_decode_linear_tail_only && group_set->groupType() == CacheGroupType::LINEAR) {
                    continue;
                }
                if (!kv_cache_groups_[static_cast<size_t>(group_id)]->prefixReuseEnabled()) {
                    mapping_valid = false;
                    break;
                }
                const auto type           = config_.group(tag).policy.group_type;
                const bool sparse_logical = cp_active
                                            && (type == CacheGroupType::LINEAR
                                                || (type == CacheGroupType::SWA && !cpCompactSwaGroup(tag, cp_mapper)));
                const auto& blocks = kv_cache_resource->blocks(batch_id, tag);
                for (size_t i = 0; i < insert_keys.size(); ++i) {
                    const size_t position = sparse_logical ? (i + 1) * static_cast<size_t>(cp_mapper->cpSize()) - 1 : i;
                    if (position >= blocks.size() || isNullBlockIdx(blocks[position])
                        || !kv_cache_resource->cacheResource(batch_id).canPublishLinearReplayBlock(tag, position)) {
                        continue;
                    }
                    resources[i][group_set_id].device_blocks[member_group_id] = blocks[position];
                }
            }
            if (!mapping_valid) {
                break;
            }
        }
        if (!mapping_valid) {
            RTP_LLM_LOG_WARNING("Hybrid insert rejected inconsistent topology group/GroupSet mapping");
            continue;
        }

        size_t publish_prefix = 0;
        for (size_t i = 0; i < resources.size(); ++i) {
            bool key_valid    = true;
            bool key_has_data = false;
            for (size_t group_set_id = 0; group_set_id < group_sets.size(); ++group_set_id) {
                auto&       device_blocks = resources[i][group_set_id].device_blocks;
                const auto& group_set     = group_sets[group_set_id];
                const auto  valid_blocks  = static_cast<size_t>(
                    std::count_if(device_blocks.begin(), device_blocks.end(), [](BlockIdxType block) {
                        return !isNullBlockIdx(block);
                    }));
                if (valid_blocks == 0 && group_set->groupType() != CacheGroupType::FULL) {
                    device_blocks.clear();
                    continue;
                }
                if (valid_blocks != device_blocks.size()) {
                    key_valid = false;
                    break;
                }
                key_has_data = true;
            }
            if (!key_valid) {
                break;
            }
            if (key_has_data) {
                publish_prefix = i + 1;
            }
        }
        if (publish_prefix == 0) {
            continue;
        }
        insert_keys.resize(publish_prefix);
        resources.resize(publish_prefix);
        size_t remote_reuse_begin = 0;
        size_t remote_reuse_end   = 0;
        if (skip_remote_reused_write_) {
            // Remote reuse is recorded only after adopting a successful load; counts use canonical keys.
            const auto& resource = kv_cache_resource->cacheResource(batch_id);
            remote_reuse_end = std::min(resource.reuseBlockNum(), publish_prefix);
            remote_reuse_begin =
                std::min(resource.reuseBlockNum() - resource.storageBackendReuseBlockNum(), remote_reuse_end);
        }
        size_t dp_rank = 0;
        if (num_dp_ranks_ > 1) {
            bool found_rank = false;
            for (size_t i = 0; i < resources.size() && !found_rank; ++i) {
                for (size_t gid = 0; gid < group_sets.size() && !found_rank; ++gid) {
                    const auto& pools = group_sets[gid]->devicePools();
                    for (size_t mid = 0; mid < resources[i][gid].device_blocks.size(); ++mid) {
                        const BlockIdxType blk = resources[i][gid].device_blocks[mid];
                        if (!isNullBlockIdx(blk) && blk > 0) {
                            dp_rank    = pools[mid]->blockToRank(blk);
                            found_rank = true;
                            break;
                        }
                    }
                }
            }
        }
        resident_prefix_length += block_tree_cache_->insert(insert_keys,
                                                            resources,
                                                            insert_info.target_tier,
                                                            insert_info.is_resident,
                                                            insert_info.request_id,
                                                            remote_reuse_begin,
                                                            remote_reuse_end,
                                                            insert_info.reuse_accounting,
                                                            dp_rank);
    }
}

std::shared_ptr<KVCacheResource> CoordinatorCacheManager::incrKVCacheRef(const KVCacheResource& kvcache_resource,
                                                                         const CacheKeysType&   cache_keys,
                                                                         bool                   is_connector) {
    if (cache_keys.empty() || kvcache_resource.groupNums() <= 0) {
        return nullptr;
    }

    const auto& groups = config_.topology().groups();
    RTP_LLM_CHECK_WITH_INFO(kvcache_resource.groupNums() == config_.groupNums(),
                            "cache resource and coordinator group counts differ");
    std::vector<const BlockIndicesType*> source_blocks_by_group;
    source_blocks_by_group.reserve(groups.size());
    for (const auto& group : groups) {
        source_blocks_by_group.push_back(&kvcache_resource.blocks(group.tag));
    }
    const auto& resource_keys = kvcache_resource.cacheKeys();

    const auto ref_type              = is_connector ? DeviceBlockRefType::PD_CONNECTOR : DeviceBlockRefType::REQUEST;
    auto selected_resource_ptr = new KVCacheResource(kvcache_resource);
    auto       deleter               = [self = shared_from_this(), ref_type](KVCacheResource* resource) {
        self->decrKVCacheRef(*resource, ref_type);
        delete resource;
    };
    std::shared_ptr<KVCacheResource> selected_resource(selected_resource_ptr, deleter);
    selected_resource->initGroups(config_.topologyPtr());

    if (is_connector && cache_keys == resource_keys) {
        // P2P projects the complete logical keys onto each rank's physical table later.
        // Keep each group's local layout intact, including sparse and reserved slots.
        for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
            const auto& blocks = *source_blocks_by_group[group_id];
            kv_cache_groups_[group_id]->reference(validReferenceBlocks(blocks), ref_type);
            const auto& tag                = groups[group_id].tag;
            auto& selected_block_ids = selected_resource->mutableBlockIds(tag);
            selected_block_ids.assign(blocks);
            // Keep the logical dummy tail when the local table has no CP block sharding.
            if (!kvcache_resource.lastBlockAligned() && blocks.size() + 1 == resource_keys.size()
                && !cpBlockRoundRobinGroup(cp_slot_mapper_, config_, tag)) {
                selected_block_ids.resize(resource_keys.size());
            }
        }
        return selected_resource;
    }

    std::unordered_map<CacheKeyType, size_t> key_to_pos;
    for (size_t i = 0; i < resource_keys.size(); ++i) {
        key_to_pos.emplace(resource_keys[i], i);
    }

    CacheKeysType                 selected_keys;
    BlockDependenciesType         selected_dependencies;
    std::vector<BlockIndicesType> selected_blocks(kv_cache_groups_.size());
    const auto&                   source_dependencies = kvcache_resource.blockDependencies();

    selected_dependencies.reserve(cache_keys.size());
    selected_keys.reserve(cache_keys.size());
    for (auto key : cache_keys) {
        auto it = key_to_pos.find(key);
        if (it == key_to_pos.end()) {
            continue;
        }
        const size_t              pos             = it->second;
        bool                      any_valid_block = false;
        std::vector<BlockIdxType> blocks_for_key(kv_cache_groups_.size(), NULL_BLOCK_IDX);
        for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
            const auto& src_blocks                        = *source_blocks_by_group[static_cast<size_t>(group_id)];
            const auto  block = pos < src_blocks.size()
                                    && kvcache_resource.canPublishLinearReplayBlock(
                                        config_.groupTags()[static_cast<size_t>(group_id)], pos) ?
                                    src_blocks[pos] : NULL_BLOCK_IDX;
            blocks_for_key[static_cast<size_t>(group_id)] = block;
            any_valid_block                               = any_valid_block || (!isNullBlockIdx(block) && block > 0);
        }
        const bool preserve_connector_tail = is_connector && !kvcache_resource.lastBlockAligned()
                                             && pos + 1 == resource_keys.size() && !selected_keys.empty();
        if (!any_valid_block && !preserve_connector_tail) {
            continue;
        }
        selected_keys.push_back(key);
        selected_dependencies.push_back(
            pos < source_dependencies.size() ?
                source_dependencies[pos] :
                BlockDependency{false, 0, static_cast<uint32_t>(selected_dependencies.size())});
        for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
            selected_blocks[static_cast<size_t>(group_id)].push_back(blocks_for_key[static_cast<size_t>(group_id)]);
        }
    }

    if (selected_keys.empty()) {
        return nullptr;
    }

    selected_resource->cacheKeys() = std::move(selected_keys);
    selected_resource->setBlockDependencies(std::move(selected_dependencies));
    for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
        kv_cache_groups_[static_cast<size_t>(group_id)]->reference(
            validReferenceBlocks(selected_blocks[static_cast<size_t>(group_id)]), ref_type);
        selected_resource->mutableBlockIds(groups[static_cast<size_t>(group_id)].tag)
            .assign(std::move(selected_blocks[static_cast<size_t>(group_id)]));
    }
    return selected_resource;
}

void CoordinatorCacheManager::decrKVCacheRef(const KVCacheResource& kvcache_resource, DeviceBlockRefType ref_type) {
    const auto& groups = config_.topology().groups();
    RTP_LLM_CHECK_WITH_INFO(kvcache_resource.groupNums() == config_.groupNums(),
                            "cache resource and coordinator group counts differ");
    std::vector<const BlockIndicesType*> blocks_by_group;
    blocks_by_group.reserve(groups.size());
    for (const auto& group : groups) {
        blocks_by_group.push_back(&kvcache_resource.blocks(group.tag));
    }
    for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
        kv_cache_groups_[group_id]->unreference(validReferenceBlocks(*blocks_by_group[group_id]), ref_type);
    }
}

bool CoordinatorCacheManager::updateKVBlock(const BatchKVCacheResourcePtr&  batch_kv_cache_resource,
                                            const std::vector<int>&         block_src_batch,
                                            bool                            copy_last_block,
                                            std::vector<TaggedBlockIdPair>& block_update_mapping) {
    block_update_mapping.clear();
    if (block_src_batch.empty()) {
        return true;
    }
    const int old_batch_size = batch_kv_cache_resource->batchSize();
    const int new_batch_size = static_cast<int>(block_src_batch.size());
    const int group_nums     = config_.groupNums();

    std::vector<int> batch_fork_count(old_batch_size, 0);
    for (const int old_batch_idx : block_src_batch) {
        RTP_LLM_CHECK_WITH_INFO(old_batch_idx >= 0 && old_batch_idx < old_batch_size,
                                "try to reuse an old batch %d that out of range %d",
                                old_batch_idx,
                                old_batch_size);
        ++batch_fork_count[old_batch_idx];
    }

    // A sole FULL group can transfer request references and reserve forked
    // tails in one pool transaction. Multi-group updates retain their existing
    // all-group reservation path below.
    const auto* sole_group          = group_nums == 1 ? &config_.topology().groups().front() : nullptr;
    const bool  atomic_single_group = sole_group && sole_group->policy.group_type == CacheGroupType::FULL
                                     && sole_group->spec
                                     && (sole_group->spec->type == KVCacheSpecType::MultiHeadAttention
                                         || sole_group->spec->type == KVCacheSpecType::MultiHeadLatentAttention);
    if (atomic_single_group) {
        const auto&                                          tag  = config_.groupTags().front();
        const auto&                                          pool = group_block_pools_.front();
        std::vector<DeviceBlockPool::RequestReferenceUpdate> reference_updates;
        size_t                                               replacement_count = 0;
        for (int i = 0; i < old_batch_size; ++i) {
            const auto& blocks = batch_kv_cache_resource->blocks(i, tag);
            if (batch_fork_count[i] == 0 && !blocks.empty()) {
                reference_updates.push_back({blocks.back(), 1, 0});
            }
        }
        for (int i = 0; i < old_batch_size; ++i) {
            const auto& blocks = batch_kv_cache_resource->blocks(i, tag);
            const int   forks  = batch_fork_count[i];
            if (forks == 1 || blocks.empty()) {
                continue;
            }
            for (size_t j = 0; j + 1 < blocks.size(); ++j) {
                reference_updates.push_back({blocks[j], 1, forks});
            }
            if (forks > 1) {
                if (copy_last_block) {
                    replacement_count += static_cast<size_t>(forks - 1);
                } else {
                    reference_updates.push_back({blocks.back(), 1, forks});
                }
            }
        }

        BatchKVCacheResource staged_resource;
        staged_resource.resetBatchSize(new_batch_size);
        std::vector<TaggedBlockIdPair>            staged_mapping;
        std::vector<std::pair<BlockIds*, size_t>> replacement_slots;
        std::vector<std::pair<int, int>>          retained_slots;
        staged_mapping.reserve(replacement_count);
        replacement_slots.reserve(replacement_count);
        retained_slots.reserve(old_batch_size);
        for (int i = 0; i < new_batch_size; ++i) {
            const int   old_idx      = block_src_batch[i];
            auto&       forks        = batch_fork_count[old_idx];
            const auto& old_resource = batch_kv_cache_resource->cacheResource(old_idx);
            if (forks == 1) {
                retained_slots.emplace_back(i, old_idx);
            } else {
                auto& fork = staged_resource.cacheResource(i);
                fork.initGroups(config_.topologyPtr(), /*materialize_layer_views=*/false);
                fork.setCacheKeys(old_resource.cacheKeys());
                fork.setDeviceReuseBlockNum(old_resource.deviceReuseBlockNum());
                fork.setMemoryReuseBlockNum(old_resource.memoryReuseBlockNum());
                fork.setDiskReuseBlockNum(old_resource.diskReuseBlockNum());
                fork.setStorageBackendReuseBlockNum(old_resource.storageBackendReuseBlockNum());
                auto& block_ids = fork.mutableBlockIds(tag);
                block_ids.assign(old_resource.blocks(tag));
                if (copy_last_block && !block_ids.blocks().empty()) {
                    const auto& blocks = block_ids.blocks();
                    staged_mapping.push_back({tag, blocks.back(), NULL_BLOCK_IDX});
                    replacement_slots.emplace_back(&block_ids, blocks.size() - 1);
                    block_ids.setAt(blocks.size() - 1, NULL_BLOCK_IDX);
                }
            }
            --forks;
        }

        BlockIndicesType replacements;
        int              required_free_blocks = 0;
        if (!pool->tryReplaceRequestReferences(
                reference_updates, static_cast<int>(replacement_count), replacements, required_free_blocks)) {
            // Eviction takes the tree lock and must run outside the pool transaction.
            const size_t dp_rank = (num_dp_ranks_ > 1 && !reference_updates.empty()) ?
                                       pool->blockToRank(reference_updates.front().block) :
                                       0;
            kv_cache_groups_.front()->ensureFreeBlocks(required_free_blocks, dp_rank);
            if (!pool->tryReplaceRequestReferences(
                    reference_updates, static_cast<int>(replacement_count), replacements, required_free_blocks)) {
                RTP_LLM_LOG_WARNING("atomic kv cache update failed, need %zu replacement blocks", replacement_count);
                return false;
            }
        }
        for (size_t i = 0; i < replacements.size(); ++i) {
            replacement_slots[i].first->setAt(replacement_slots[i].second, replacements[i]);
            staged_mapping[i].dst = replacements[i];
        }
        static_assert(std::is_nothrow_move_assignable_v<KVCacheResource>);
        for (const auto& [new_idx, old_idx] : retained_slots) {
            staged_resource.moveBatchResource(new_idx, std::move(batch_kv_cache_resource->cacheResource(old_idx)));
        }
        batch_kv_cache_resource->swap(staged_resource);
        block_update_mapping.swap(staged_mapping);
        return true;
    }

    std::vector<int> new_blocks_num(static_cast<size_t>(group_nums), 0);
    for (int old_batch_idx = 0; old_batch_idx < old_batch_size; ++old_batch_idx) {
        const int fork_count = batch_fork_count[old_batch_idx];
        if (fork_count > 1 && copy_last_block) {
            for (int group_id = 0; group_id < group_nums; ++group_id) {
                const auto& tag = config_.groupTags()[static_cast<size_t>(group_id)];
                if (!batch_kv_cache_resource->blocks(old_batch_idx, tag).empty()) {
                    new_blocks_num[static_cast<size_t>(group_id)] += fork_count - 1;
                }
            }
        }
    }

    // Transfer request ownership from dropped batches before allocating new
    // blocks. This keeps the operation transactional while allowing net-feasible
    // drop-and-fork updates to succeed when the pool is otherwise full.
    std::vector<BlockIndicesType>                      replacement_blocks(static_cast<size_t>(group_nums));
    std::vector<BlockIndicesType>                      allocated_replacements(static_cast<size_t>(group_nums));
    std::vector<std::unordered_map<BlockIdxType, int>> transferred_ref_counts(static_cast<size_t>(group_nums));
    for (int group_id = 0; group_id < group_nums; ++group_id) {
        const auto&                           tag = config_.groupTags()[static_cast<size_t>(group_id)];
        std::unordered_set<BlockIdxType>      retained_blocks;
        std::unordered_map<BlockIdxType, int> dropped_block_counts;
        for (int old_batch_idx = 0; old_batch_idx < old_batch_size; ++old_batch_idx) {
            for (const auto block : batch_kv_cache_resource->blocks(old_batch_idx, tag)) {
                if (isNullBlockIdx(block) || block <= 0) {
                    continue;
                }
                if (batch_fork_count[old_batch_idx] == 0) {
                    ++dropped_block_counts[block];
                } else {
                    retained_blocks.insert(block);
                }
            }
        }

        auto&     replacements = replacement_blocks[static_cast<size_t>(group_id)];
        auto&     transferred  = transferred_ref_counts[static_cast<size_t>(group_id)];
        const int need         = new_blocks_num[static_cast<size_t>(group_id)];
        for (int old_batch_idx = 0; old_batch_idx < old_batch_size && static_cast<int>(replacements.size()) < need;
             ++old_batch_idx) {
            if (batch_fork_count[old_batch_idx] != 0) {
                continue;
            }
            const auto& dropped = batch_kv_cache_resource->blocks(old_batch_idx, tag);
            if (dropped.empty()) {
                continue;
            }
            const auto block = dropped.back();
            if (!isNullBlockIdx(block) && block > 0 && dropped_block_counts[block] == 1 && !retained_blocks.count(block)
                && !transferred.count(block)
                && group_block_pools_[static_cast<size_t>(group_id)]->isExclusiveRequestBlock(block)) {
                replacements.push_back(block);
                transferred[block] = 1;
            }
        }
    }

    auto rollback_replacements = [&]() {
        for (int group_id = 0; group_id < group_nums; ++group_id) {
            auto& blocks = allocated_replacements[static_cast<size_t>(group_id)];
            kv_cache_groups_[static_cast<size_t>(group_id)]->unreference(blocks);
            blocks.clear();
        }
    };
    const size_t multi_group_dp_rank = num_dp_ranks_ > 1 ? inferDpRankFromResource(*batch_kv_cache_resource) : 0;
    for (int group_id = 0; group_id < group_nums; ++group_id) {
        const int need_blocks = new_blocks_num[static_cast<size_t>(group_id)];
        auto&     reserved    = replacement_blocks[static_cast<size_t>(group_id)];
        reserved.reserve(static_cast<size_t>(need_blocks));
        for (int i = static_cast<int>(reserved.size()); i < need_blocks; ++i) {
            BlockIds   one_block;
            const bool ok = kv_cache_groups_[static_cast<size_t>(group_id)]->malloc(
                one_block,
                kv_cache_groups_[static_cast<size_t>(group_id)]->seqSizePerBlock(),
                false,
                0,
                nullptr,
                {},
                multi_group_dp_rank);
            const auto& blocks = one_block.blocks();
            if (ok && blocks.size() == 1 && !isNullBlockIdx(blocks.front())) {
                reserved.push_back(blocks.front());
                allocated_replacements[static_cast<size_t>(group_id)].push_back(blocks.front());
                continue;
            }
            if (!blocks.empty()) {
                allocated_replacements[static_cast<size_t>(group_id)].insert(
                    allocated_replacements[static_cast<size_t>(group_id)].end(), blocks.begin(), blocks.end());
            }
            RTP_LLM_LOG_WARNING(
                "reserve replacement block failed for hybrid kv cache update, group=%d need=%d reserved=%zu",
                group_id,
                need_blocks,
                reserved.size());
            rollback_replacements();
            return false;
        }
    }

    for (int old_batch_idx = 0; old_batch_idx < old_batch_size; ++old_batch_idx) {
        if (batch_fork_count[old_batch_idx] != 0) {
            continue;
        }
        for (int group_id = 0; group_id < group_nums; ++group_id) {
            const auto&      tag = config_.groupTags()[static_cast<size_t>(group_id)];
            BlockIndicesType to_free;
            auto&            transferred = transferred_ref_counts[static_cast<size_t>(group_id)];
            for (const auto block : batch_kv_cache_resource->blocks(old_batch_idx, tag)) {
                if (isNullBlockIdx(block) || block <= 0) {
                    continue;
                }
                auto it = transferred.find(block);
                if (it != transferred.end() && it->second > 0) {
                    --it->second;
                } else {
                    to_free.push_back(block);
                }
            }
            kv_cache_groups_[static_cast<size_t>(group_id)]->unreference(to_free);
        }
    }

    std::vector<KVCacheResource> old_resources;
    batch_kv_cache_resource->resetAndReturnOldResources(new_batch_size, old_resources);
    batch_kv_cache_resource->initGroups(config_.topologyPtr());
    std::vector<size_t> next_replacement(static_cast<size_t>(group_nums), 0);

    for (int new_batch_idx = 0; new_batch_idx < new_batch_size; ++new_batch_idx) {
        const int old_batch_idx = block_src_batch[new_batch_idx];
        auto&     fork_count    = batch_fork_count[old_batch_idx];
        RTP_LLM_CHECK_WITH_INFO(fork_count > 0, "old batch %d has been forked too many times", old_batch_idx);

        if (fork_count == 1) {
            batch_kv_cache_resource->moveBatchResource(new_batch_idx, std::move(old_resources[old_batch_idx]));
        } else {
            const auto& old_resource = old_resources[old_batch_idx];
            auto&       fork         = batch_kv_cache_resource->cacheResource(new_batch_idx);
            batch_kv_cache_resource->setBatchCacheKeys(new_batch_idx, old_resource.cacheKeys());
            fork.setDeviceReuseBlockNum(old_resource.deviceReuseBlockNum());
            fork.setMemoryReuseBlockNum(old_resource.memoryReuseBlockNum());
            fork.setDiskReuseBlockNum(old_resource.diskReuseBlockNum());
            fork.setStorageBackendReuseBlockNum(old_resource.storageBackendReuseBlockNum());
            for (int group_id = 0; group_id < group_nums; ++group_id) {
                const auto& tag       = config_.groupTags()[static_cast<size_t>(group_id)];
                auto&       block_ids = batch_kv_cache_resource->mutableBlockIds(new_batch_idx, tag);
                kv_cache_groups_[static_cast<size_t>(group_id)]->reference(block_ids,
                                                                           old_resource.blocks(tag));
                // Preserve the reclaimed-prefix marker when a forked row re-references
                // the source group blocks (linear history reclaim bookkeeping).
                block_ids.setReclaimedPrefixBlocks(old_resource.blockIds(tag).reclaimedPrefixBlocks());

                if (copy_last_block && !block_ids.blocks().empty()) {
                    const int  old_block       = block_ids.popBack();
                    const bool old_block_valid = !isNullBlockIdx(old_block) && old_block > 0;
                    if (old_block_valid) {
                        kv_cache_groups_[static_cast<size_t>(group_id)]->unreference({old_block});
                    }

                    auto&      reserved     = replacement_blocks[static_cast<size_t>(group_id)];
                    const auto reserved_idx = next_replacement[static_cast<size_t>(group_id)]++;
                    RTP_LLM_CHECK_WITH_INFO(reserved_idx < reserved.size(),
                                            "missing reserved replacement block for hybrid kv cache update, group=%d",
                                            group_id);
                    const int new_block = reserved[reserved_idx];
                    block_ids.add({new_block});
                    if (old_block_valid && !isNullBlockIdx(new_block) && new_block > 0) {
                        block_update_mapping.push_back({tag, old_block, new_block});
                    }
                }
            }
        }
        --fork_count;
    }
    for (int group_id = 0; group_id < group_nums; ++group_id) {
        RTP_LLM_CHECK_WITH_INFO(
            next_replacement[static_cast<size_t>(group_id)] == replacement_blocks[static_cast<size_t>(group_id)].size(),
            "unused replacement blocks after hybrid kv cache update, group=%d used=%zu reserved=%zu",
            group_id,
            next_replacement[static_cast<size_t>(group_id)],
            replacement_blocks[static_cast<size_t>(group_id)].size());
    }
    return true;
}

int CoordinatorCacheManager::seqSizePerBlock() const {
    return static_cast<int>(config_.seq_size_per_block);
}

void CoordinatorCacheManager::rollbackBlockIdsToSize(int group_id, BlockIds& block_ids, size_t original_size) {
    if (block_ids.blocksNum() <= original_size) {
        return;
    }
    const auto&            blocks = block_ids.blocks();
    const BlockIndicesType blocks_to_free(blocks.begin() + original_size, blocks.end());
    block_ids.resize(original_size);
    kv_cache_groups_[static_cast<size_t>(group_id)]->unreference(blocks_to_free);
}

void CoordinatorCacheManager::rollbackInitMalloc(BatchKVCacheResource&                kv_resource,
                                                 const std::vector<BlockIndicesType>& referenced_blocks,
                                                 const std::vector<size_t>&           original_sizes) {
    for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
        const auto&  tag           = config_.groupTags()[static_cast<size_t>(group_id)];
        auto&        block_ids     = kv_resource.mutableBlockIds(0, tag);
        const size_t original_size = original_sizes.empty() ? 0 : original_sizes[static_cast<size_t>(group_id)];
        if (block_ids.blocksNum() > original_size) {
            rollbackBlockIdsToSize(group_id, block_ids, original_size);
        }
        if (static_cast<size_t>(group_id) < referenced_blocks.size()) {
            kv_cache_groups_[static_cast<size_t>(group_id)]->unreference(
                referenced_blocks[static_cast<size_t>(group_id)]);
        }
        block_ids.resize(0);
    }
    kv_resource.cacheResource(0).setDeviceReuseBlockNum(0);
}

MemoryType CoordinatorCacheManager::memoryTypeForGroup(int group_id) const {
    (void)group_id;
    return allocation_type_ == AllocationType::DEVICE ? MemoryType::MEMORY_GPU : MemoryType::MEMORY_CPU;
}

int CoordinatorCacheManager::getNeedBlocks(const MallocInfo& malloc_info) const {
    if (!malloc_info.batch_kv_cache_resource || !malloc_info.complete_token_ids) {
        return 0;
    }
    const auto& cp_mapper          = cp_slot_mapper_;
    const int   batch_size         = malloc_info.batch_kv_cache_resource->batchSize();
    const int   total_seq_len      = malloc_info.complete_token_ids->totalSeqLength();
    const int   raw_common_seq_len = std::min(malloc_info.complete_token_ids->commonSeqLength(), total_seq_len);
    const int   raw_seq_len        = malloc_info.complete_token_ids->seqLength();
    const int   reserve_step       = malloc_info.complete_token_ids->getReserveStep();

    int common_blocks_total = 0;
    int extra_blocks_total  = 0;
    int replay_blocks_total = 0;
    for (int group_id = 0; group_id < static_cast<int>(kv_cache_groups_.size()); ++group_id) {
        const auto& tag              = config_.groupTags()[static_cast<size_t>(group_id)];
        const auto  group            = kv_cache_groups_[static_cast<size_t>(group_id)];
        const bool  reuse_enabled    = reuseEnabledForGroup(malloc_info, config_, tag);
        // Reuse length is always the group's own row: curBlocksNum() (the
        // cross-group max row) would overstate reuse for short-row groups and
        // under-count their fresh-block demand on mixed-length topologies.
        const int   reuse_blocks_len = reuse_enabled ? malloc_info.batch_kv_cache_resource->blocksNum(0, tag) : 0;
        const int   group_common_seq = cpEffectiveSeqLenForGroup(cp_mapper, config_, tag, raw_common_seq_len);
        const int   group_seq_len    = cpEffectiveSeqLenForGroup(cp_mapper, config_, tag, raw_seq_len);
        if (isMutableLinearReplayGroup(config_, malloc_info.batch_kv_cache_resource->cacheResource(0), group_id)) {
            for (int batch = 0; batch < batch_size; ++batch) {
                replay_blocks_total += replayTailNeedBlocks(
                    malloc_info.batch_kv_cache_resource->cacheResource(batch),
                    config_.groups()[static_cast<size_t>(group_id)], group_seq_len);
            }
            continue;
        }
        const int  group_reserve      = config_.isLinearReplayGroup(group_id) ? 0 : reserve_step;
        const auto required_positions = chunkRequiredPositions(malloc_info, *group, group_reserve);
        const auto  need               = group->getNeedBlocks(group_common_seq,
                                               group_seq_len,
                                               group_reserve,
                                               reuse_blocks_len,
                                               reuse_enabled,
                                               required_positions);
        common_blocks_total += need.common_blocks;
        extra_blocks_total += need.extra_blocks;
    }
    return common_blocks_total + batch_size * extra_blocks_total + replay_blocks_total;
}

int CoordinatorCacheManager::estimatePeakNeedBlocks(const KVCacheResource& kv_cache_resource,
                                                    int                    seq_len,
                                                    int                    remaining_tokens,
                                                    int                    reserve_step,
                                                    bool                   enable_reuse_cache,
                                                    LinearCachePolicy      linear_cache_policy,
                                                    int                    writeback_alignment_tokens) const {
    const bool reclaim_history = linear_cache_policy == LinearCachePolicy::RECLAIM_COMMITTED
                                 && canReclaimLinearHistory(/*batch_size=*/1, enable_reuse_cache);
    int need_blocks = 0;
    for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
        const auto& tag = config_.groupTags()[static_cast<size_t>(group_id)];
        if (isMutableLinearReplayGroup(config_, kv_cache_resource, group_id)) {
            need_blocks += replayTailNeedBlocks(
                kv_cache_resource, config_.groups()[static_cast<size_t>(group_id)], seq_len + remaining_tokens);
            continue;
        }
        const bool  group_reuse =
            reuseCacheForGroup(enable_reuse_cache, config_.group(tag).policy.group_type, linear_cache_policy);
        need_blocks += kv_cache_groups_[static_cast<size_t>(group_id)]->estimatePeakNeedBlocks(
            seq_len,
            kv_cache_resource.blocks(tag),
            remaining_tokens,
            config_.isLinearReplayGroup(group_id) ? 0 : reserve_step,
            group_reuse,
            reclaim_history && !config_.isLinearReplayGroup(group_id),
            writebackExtraTailBlocks(writeback_alignment_tokens, *kv_cache_groups_[static_cast<size_t>(group_id)]));
    }
    return need_blocks;
}

int CoordinatorCacheManager::estimateInitialBatchPeakNeedBlocks(int               seq_len,
                                                                int               common_seq_len,
                                                                int               remaining_tokens,
                                                                int               reserve_step,
                                                                bool              enable_reuse_cache,
                                                                int               target_batch_size,
                                                                LinearCachePolicy linear_cache_policy,
                                                                int               writeback_alignment_tokens) const {
    const bool reclaim_history = linear_cache_policy == LinearCachePolicy::RECLAIM_COMMITTED
                                 && canReclaimLinearHistory(std::max(1, target_batch_size), enable_reuse_cache);
    int peak_blocks = 0;
    for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
        const auto& group = kv_cache_groups_[group_id];
        const auto& tag   = config_.groupTags()[group_id];
        const bool  group_reuse =
            reuseCacheForGroup(enable_reuse_cache, config_.group(tag).policy.group_type, linear_cache_policy);
        peak_blocks += group->estimateInitialBatchPeakNeedBlocks(
            seq_len,
            common_seq_len,
            remaining_tokens,
            config_.isLinearReplayGroup(group_id) ? 0 : reserve_step,
            group_reuse,
            target_batch_size,
            reclaim_history && !config_.isLinearReplayGroup(group_id),
            writebackExtraTailBlocks(writeback_alignment_tokens, *group));
    }
    return peak_blocks;
}

void CoordinatorCacheManager::checkCPShardedMallocResult(const MallocInfo& malloc_info) const {
    if (!cp_slot_mapper_ || !cp_slot_mapper_->isSharded()) {
        return;
    }

    const auto& kv_resource  = malloc_info.batch_kv_cache_resource;
    const int   seq_len      = malloc_info.incrSeqLen();
    const int   reserve_step = malloc_info.complete_token_ids->getReserveStep();

    for (int batch_id = 0; batch_id < kv_resource->batchSize(); ++batch_id) {
        for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
            const auto& tag = config_.groupTags()[static_cast<size_t>(group_id)];
            if (!cpBlockRoundRobinGroup(cp_slot_mapper_, config_, tag)) {
                continue;
            }
            const int effective_seq_len = cpEffectiveSeqLenForGroup(cp_slot_mapper_, config_, tag, seq_len);
            const int expected_blocks =
                kv_cache_groups_[static_cast<size_t>(group_id)]->needBlocksNum(effective_seq_len, 0, reserve_step);
            const int actual_blocks = kv_resource->blocksNum(batch_id, tag);
            RTP_LLM_CHECK_WITH_INFO(actual_blocks == expected_blocks,
                                    "CP invariant violated: batch=%d group=%d blocks=%d != expected_local_blocks=%d "
                                    "(seq_len=%d, effective_seq_len=%d, reserve_step=%d, cp_size=%d, "
                                    "block_size=%d, cacheKeys=%zu)",
                                    batch_id,
                                    group_id,
                                    actual_blocks,
                                    expected_blocks,
                                    seq_len,
                                    effective_seq_len,
                                    reserve_step,
                                    cp_slot_mapper_->cpSize(),
                                    cp_slot_mapper_->blockSize(),
                                    kv_resource->cacheKeys(batch_id).size());
        }
    }
}

int CoordinatorCacheManager::singleBatchNeedBlocks(const BatchKVCacheResourcePtr& batch_kv_cache_resource,
                                                   int                            seq_len,
                                                   int                            reserve_step) const {
    int need_blocks = 0;
    for (int group_id = 0; group_id < config_.groupNums(); ++group_id) {
        const auto& tag               = config_.groupTags()[static_cast<size_t>(group_id)];
        const int   effective_seq_len = cpEffectiveSeqLenForGroup(cp_slot_mapper_, config_, tag, seq_len);
        if (isMutableLinearReplayGroup(config_, batch_kv_cache_resource->cacheResource(0), group_id)) {
            need_blocks += replayTailNeedBlocks(batch_kv_cache_resource->cacheResource(0),
                                                config_.groups()[static_cast<size_t>(group_id)],
                                                effective_seq_len);
            continue;
        }
        const int   cur_blocks        = batch_kv_cache_resource->blocksNum(0, tag);
        need_blocks += kv_cache_groups_[static_cast<size_t>(group_id)]->needBlocksNum(
            effective_seq_len, cur_blocks, config_.isLinearReplayGroup(group_id) ? 0 : reserve_step);
    }
    return need_blocks;
}

bool CoordinatorCacheManager::doInit() {
    RTP_LLM_CHECK_WITH_INFO(config_.groupNums() > 0, "no cache groups found in CacheConfig");

    const int group_nums = config_.groupNums();
    group_block_pools_.reserve(static_cast<size_t>(group_nums));
    kv_cache_groups_.reserve(static_cast<size_t>(group_nums));

    static constexpr double kBytesPerMB = 1024.0 * 1024.0;
    std::ostringstream      pool_summary;
    size_t                  pool_total_bytes  = 0;
    size_t                  pool_total_blocks = 0;
    bool                    has_pool          = false;

    std::vector<DeviceBlockPoolConfig> group_pool_configs;
    group_pool_configs.reserve(static_cast<size_t>(group_nums));
    const auto& topology_groups = config_.topology().groups();
    for (const auto& group : topology_groups) {
        const int              group_id    = static_cast<int>(group_pool_configs.size());
        DeviceBlockPoolConfig pool_config = DeviceBlockPoolConfigHelper::createConfigForGroup(config_, group);
        pool_config.num_dp_ranks          = num_dp_ranks_;
        const CacheGroupPolicy policy      = group.policy;
        if (policy.memory_placement == CacheMemoryPlacement::DEVICE) {
            pool_config.use_pinned_cpu_backing = allocation_type_ == AllocationType::HOST;
            pool_config.use_device_malloc_backing =
                use_device_malloc_block_pool_ && allocation_type_ == AllocationType::DEVICE;
        } else if (policy.memory_placement == CacheMemoryPlacement::HOST_PINNED) {
            pool_config.use_pinned_cpu_backing    = true;
            pool_config.use_device_malloc_backing = false;
        } else {
            RTP_LLM_LOG_ERROR("unsupported cache memory placement=%d for group=%d",
                              static_cast<int>(policy.memory_placement),
                              group_id);
            return false;
        }
        const auto tag        = group.tag;
        const auto group_type = group.policy.group_type;
        appendPoolSummary(pool_summary, has_pool, group_id, tag, group_type, pool_config);
        pool_total_bytes += pool_config.total_size_bytes;
        pool_total_blocks += pool_config.physical_block_count;
        group_pool_configs.push_back(std::move(pool_config));
    }

    if (has_pool) {
        const auto summary = pool_summary.str();
        RTP_LLM_LOG_INFO("CoordinatorCacheManager pool summary: pools=[%s], total_size=%zu bytes total_size_mb=%.2f "
                         "total_blocks=%zu",
                         summary.c_str(),
                         pool_total_bytes,
                         static_cast<double>(pool_total_bytes) / kBytesPerMB,
                         pool_total_blocks);
    }

    int group_id = 0;
    for (const auto& cache_group : topology_groups) {
        const auto& pool_config = group_pool_configs[static_cast<size_t>(group_id)];
        const auto  group_type  = cache_group.policy.group_type;
        auto group_pool = std::make_shared<DeviceBlockPool>(std::make_shared<const DeviceBlockPoolConfig>(pool_config));
        RTP_LLM_CHECK_WITH_INFO(group_pool->init(),
                                "Failed to initialize block pool %s(group %d)",
                                pool_config.pool_name.c_str(),
                                group_id);

        SingleTypeCacheManagerPtr group;
        if (group_type == CacheGroupType::LINEAR) {
            group = std::make_shared<LinearCacheManager>(
                cache_group, group_pool, group_id, config_.reuse_cache_tail_blocks);
            linear_group_ids_.push_back(group_id);
        } else if (group_type == CacheGroupType::SWA) {
            group =
                std::make_shared<SWACacheManager>(cache_group, group_pool, group_id, config_.reuse_cache_tail_blocks);
            swa_group_ids_.push_back(group_id);
        } else {
            group = std::make_shared<FullCacheManager>(cache_group, group_pool, group_id);
            full_group_ids_.push_back(group_id);
        }

        RTP_LLM_CHECK_WITH_INFO(group->init(config_.layerIdsForGroup(cache_group.tag)),
                                "Failed to initialize SingleTypeCacheManager %s(group_id %d)",
                                pool_config.pool_name.c_str(),
                                group_id);
        RTP_LLM_CHECK_WITH_INFO(group->tag() == cache_group.tag && group->blockPool() == group_pool,
                                "cache manager/pool binding mismatch for tag %s",
                                cache_group.tag.c_str());
        group_block_pools_.push_back(group_pool);
        kv_cache_groups_.push_back(group);
        ++group_id;
    }

#if USING_CUDA || USING_ROCM
    if (allocation_type_ == AllocationType::DEVICE && group_nums == 1
        && topology_groups.front().policy.group_type == CacheGroupType::FULL) {
        const auto&                    group         = topology_groups.front();
        const auto                     kv_tensors    = kv_cache_groups_.front()->allLayerCacheBase();
        const auto                     scale_tensors = kv_cache_groups_.front()->allLayerScaleCacheBase();
        std::vector<GpuBlockCopyPlane> planes;
        for (int layer_id : config_.layerIdsForGroup(group.tag)) {
            const auto& physical_group = config_.physicalGroupForLayer(layer_id, group.tag);
            const auto  kv_it          = kv_tensors.find(layer_id);
            RTP_LLM_CHECK_WITH_INFO(kv_it != kv_tensors.end(),
                                    "missing KV storage for layer %d, cache group %s",
                                    layer_id,
                                    group.tag.c_str());
            GpuBlockCopyPlane plane{kv_it->second, physical_group.kvBlockStrideBytes()};
#if USING_CUDA
            const auto spec = std::dynamic_pointer_cast<const MHAKVCacheSpec>(group.spec);
            // Only dense, unquantized HND pages have a known per-head token layout.
            if (spec && spec->headDim() > 0 && spec->localKvHeads() > 0 && !config_.use_mla && !config_.is_sparse
                && !config_.use_opaque_kv_cache_store && physical_group.kvScaleStrideBytes() == 0
                && spec->scale_block_size_bytes() == 0 && spec->kernel_seq_size_per_block == spec->seq_size_per_block
                && (spec->memoryLayoutDType() == DataType::TYPE_BF16
                    || spec->memoryLayoutDType() == DataType::TYPE_FP16)
                && plane.blocks.scalar_type()
                       == (spec->memoryLayoutDType() == DataType::TYPE_BF16 ? torch::kBFloat16 : torch::kFloat16)
                && plane.copy_bytes == spec->block_size_bytes()
                && plane.copy_bytes <= std::numeric_limits<uint32_t>::max()
                && plane.blocks.stride(0) * plane.blocks.element_size() == plane.copy_bytes
                && spec->k_block_size_bytes()
                       == size_t(spec->localKvHeads()) * spec->headDim() * spec->seq_size_per_block * 2) {
                plane.tokens_per_block = spec->seq_size_per_block;
                plane.token_bytes      = spec->headDim() * 2;
            }
#endif
            planes.push_back(std::move(plane));
            if (physical_group.kvScaleStrideBytes() > 0) {
                const auto scale_it = scale_tensors.find(layer_id);
                RTP_LLM_CHECK_WITH_INFO(scale_it != scale_tensors.end(),
                                        "missing KV scale storage for layer %d, cache group %s",
                                        layer_id,
                                        group.tag.c_str());
                planes.push_back({scale_it->second, physical_group.kvScaleStrideBytes()});
            }
        }
        const bool supported = !planes.empty() && std::all_of(planes.begin(), planes.end(), [](const auto& plane) {
            return plane.blocks.defined() && plane.blocks.is_cuda() && plane.blocks.dim() > 0
                   && plane.blocks.size(0) > 0 && plane.blocks.stride(0) > 0 && plane.copy_bytes > 0
                   && plane.copy_bytes <= plane.blocks.stride(0) * plane.blocks.element_size();
        });
        if (supported) {
            gpu_block_copy_ = GpuBlockCopy::create(std::move(planes));
            RTP_LLM_LOG_INFO("GPU block ID copy enabled for single-group KV forward updates");
        }
    }
#endif
    RTP_LLM_LOG_INFO("CoordinatorCacheManager init success, group pools=%zu", group_block_pools_.size());
    return true;
}

size_t CoordinatorCacheManager::groupIdForTag(std::string_view tag) const {
    const auto& tags = config_.groupTags();
    const auto  it   = std::find(tags.begin(), tags.end(), tag);
    RTP_LLM_CHECK_WITH_INFO(it != tags.end(), "unknown cache group tag %.*s", static_cast<int>(tag.size()), tag.data());
    return static_cast<size_t>(std::distance(tags.begin(), it));
}

int CoordinatorCacheManager::defaultGroupIdForLayer(int layer_id) const {
    if (layer_id < 0 || static_cast<size_t>(layer_id) >= config_.layer_all_num()) {
        RTP_LLM_FAIL("invalid layer_id=%d", layer_id);
    }
    const auto& group    = config_.topology().soleGroupForLayer(layer_id);
    const int   group_id = static_cast<int>(groupIdForTag(group.tag));
    RTP_LLM_CHECK_WITH_INFO(group_id >= 0 && group_id < static_cast<int>(kv_cache_groups_.size()),
                            "invalid default group id %d for layer %d",
                            group_id,
                            layer_id);
    return group_id;
}

int CoordinatorCacheManager::validateGroupIdForLayer(int layer_id, int group_id) const {
    RTP_LLM_CHECK_WITH_INFO(group_id >= 0 && group_id < static_cast<int>(kv_cache_groups_.size()),
                            "invalid group id %d for layer %d",
                            group_id,
                            layer_id);
    RTP_LLM_CHECK_WITH_INFO(layer_id >= 0 && static_cast<size_t>(layer_id) < config_.layer_all_num(),
                            "invalid layer id %d for layer_all_num=%u",
                            layer_id,
                            config_.layer_all_num());
    (void)config_.groupForLayer(layer_id, config_.groupTags()[static_cast<size_t>(group_id)]);
    return group_id;
}

GroupedCacheLayerLayout CoordinatorCacheManager::allLayerCacheBase() const {
    const auto topology = config_.topologyPtr();
    RTP_LLM_CHECK_WITH_INFO(kv_cache_groups_.size() == topology->groups().size(),
                            "cache group count=%zu topology count=%zu",
                            kv_cache_groups_.size(),
                            topology->groups().size());

    GroupedCacheLayerLayout::GroupLayouts groups;
    for (size_t group_id = 0; group_id < kv_cache_groups_.size(); ++group_id) {
        std::vector<BlockBufferPtrInfo> layers(topology->layers().size());
        const auto                      layer_tensors = kv_cache_groups_[group_id]->allLayerCacheBase();
        const auto                      scale_tensors = kv_cache_groups_[group_id]->allLayerScaleCacheBase();
        for (const auto& [layer_id, tensor] : layer_tensors) {
            RTP_LLM_CHECK_WITH_INFO(layer_id >= 0 && static_cast<size_t>(layer_id) < layers.size(),
                                    "layer_id %d out of group kv layout range %zu",
                                    layer_id,
                                    layers.size());
            layers[static_cast<size_t>(layer_id)].kv_addr = tensor;
        }
        for (const auto& [layer_id, tensor] : scale_tensors) {
            RTP_LLM_CHECK_WITH_INFO(layer_id >= 0 && static_cast<size_t>(layer_id) < layers.size(),
                                    "layer_id %d out of group scale layout range %zu",
                                    layer_id,
                                    layers.size());
            layers[static_cast<size_t>(layer_id)].kv_scale_addr = tensor;
        }
        groups.emplace(topology->groups()[group_id].tag, CacheLayerLayout(std::move(layers)));
    }
    return GroupedCacheLayerLayout(topology, std::move(groups));
}

BlockAddrInfo CoordinatorCacheManager::convertIndexToAddr(int layer_id, int block_id) const {
    const int group_id = defaultGroupIdForLayer(layer_id);
    return kv_cache_groups_[static_cast<size_t>(group_id)]->convertIndexToAddr(layer_id, block_id);
}

std::vector<BlockInfo> CoordinatorCacheManager::convertIndexToBuffer(int layer_id, int block_id) const {
    const int group_id = defaultGroupIdForLayer(layer_id);
    return kv_cache_groups_[static_cast<size_t>(group_id)]->convertIndexToBuffer(layer_id, block_id);
}

std::vector<BlockInfo>
CoordinatorCacheManager::convertIndexToBuffer(int layer_id, int block_id, int partition_count, int partition_id) const {
    const int group_id = defaultGroupIdForLayer(layer_id);
    return kv_cache_groups_[static_cast<size_t>(group_id)]->convertIndexToBuffer(
        layer_id, block_id, partition_count, partition_id);
}

BlockAddrInfo
CoordinatorCacheManager::convertIndexToAddr(int layer_id, const std::string& group_tag, int block_id) const {
    const auto group_id = static_cast<int>(groupIdForTag(group_tag));
    validateGroupIdForLayer(layer_id, group_id);
    return kv_cache_groups_[static_cast<size_t>(group_id)]->convertIndexToAddr(layer_id, block_id);
}

std::vector<BlockInfo>
CoordinatorCacheManager::convertIndexToBuffer(int layer_id, const std::string& group_tag, int block_id) const {
    const auto group_id = static_cast<int>(groupIdForTag(group_tag));
    validateGroupIdForLayer(layer_id, group_id);
    return kv_cache_groups_[static_cast<size_t>(group_id)]->convertIndexToBuffer(layer_id, block_id);
}

std::vector<BlockInfo> CoordinatorCacheManager::convertIndexToBuffer(
    int layer_id, const std::string& group_tag, int block_id, int partition_count, int partition_id) const {
    const auto group_id = static_cast<int>(groupIdForTag(group_tag));
    validateGroupIdForLayer(layer_id, group_id);
    return kv_cache_groups_[static_cast<size_t>(group_id)]->convertIndexToBuffer(
        layer_id, block_id, partition_count, partition_id);
}

void CoordinatorCacheManager::blockBatchCopy(const BlockIdPair* begin_ptr, const BlockIdPair* end_ptr) {
    if (end_ptr == begin_ptr) {
        return;
    }

    RTP_LLM_CHECK_WITH_INFO(config_.topology().hasOneGroupPerLayer(),
                            "legacy layer-only block copy requires exactly one cache group per layer");
    std::vector<TaggedBlockIdPair> tagged_mappings;
    tagged_mappings.reserve(static_cast<size_t>(end_ptr - begin_ptr) * config_.topology().groups().size());
    for (const auto& group : config_.topology().groups()) {
        for (auto it = begin_ptr; it != end_ptr; ++it) {
            tagged_mappings.push_back({group.tag, it->src, it->dst});
        }
    }
    blockBatchCopyByGroup(tagged_mappings);
}

void CoordinatorCacheManager::blockBatchCopyForForward(const torch::Tensor&            copy_mapping,
                                                       const std::vector<std::string>& group_tags,
                                                       const torch::Tensor&            valid_token_lengths) {
    RTP_LLM_CHECK_WITH_INFO(copy_mapping.defined() && copy_mapping.device().is_cpu()
                                && copy_mapping.scalar_type() == torch::kInt32 && copy_mapping.is_contiguous()
                                && copy_mapping.dim() == 2 && copy_mapping.size(1) == 3,
                            "cache update mapping must be a contiguous CPU int32 [N,3] tensor");
    std::unordered_set<std::string> seen;
    for (const auto& tag : group_tags) {
        RTP_LLM_CHECK_WITH_INFO(!tag.empty() && seen.insert(tag).second,
                                "cache update mapping tags must be non-empty and unique: tag=%s",
                                tag.c_str());
    }
    if (gpu_block_copy_ && group_tags.size() == 1 && group_tags.front() == config_.groupTags().front()) {
        gpu_block_copy_->copy(copy_mapping,
                              cp_slot_mapper_ && cp_slot_mapper_->isSharded() ? torch::Tensor() : valid_token_lengths);
        return;
    }
    std::vector<TaggedBlockIdPair> mappings;
    mappings.reserve(static_cast<size_t>(copy_mapping.size(0)));
    const auto* rows = copy_mapping.data_ptr<int32_t>();
    for (int64_t i = 0; i < copy_mapping.size(0); ++i) {
        const auto row = rows[3 * i];
        RTP_LLM_CHECK_WITH_INFO(row >= 0 && static_cast<size_t>(row) < group_tags.size(),
                                "cache update mapping payload row is out of range: row=%d",
                                row);
        mappings.push_back({group_tags[row], rows[3 * i + 1], rows[3 * i + 2]});
    }
    blockBatchCopyByGroup(mappings);
}

void CoordinatorCacheManager::blockBatchCopyByGroup(const std::vector<TaggedBlockIdPair>& copy_mapping) {
    if (copy_mapping.empty()) {
        return;
    }

    size_t copy_nums[BatchCopyParams::TYPE_SIZE] = {};
    for (const auto& mapping : copy_mapping) {
        const auto layer_ids = config_.layerIdsForGroup(mapping.tag);
        if (layer_ids.empty()) {
            continue;
        }
        const auto group_id = static_cast<int>(groupIdForTag(mapping.tag));
        RTP_LLM_CHECK_WITH_INFO(
            static_cast<size_t>(group_id) < group_block_pools_.size(), "missing block pool for group %d", group_id);
        const auto copy_type =
            BatchCopyParams::get_copy_type(group_block_pools_[static_cast<size_t>(group_id)]->where(),
                                           group_block_pools_[static_cast<size_t>(group_id)]->where());
        for (int layer_id : layer_ids) {
            const auto& physical_group = config_.physicalGroupForLayer(layer_id, mapping.tag);
            copy_nums[copy_type] += physical_group.kvScaleStrideBytes() > 0 ? 2 : 1;
        }
    }

    BatchCopyParams copy_params;
    for (size_t i = 0; i < BatchCopyParams::TYPE_SIZE; ++i) {
        copy_params.reserve(static_cast<BatchCopyParams::CopyType>(i), copy_nums[i]);
    }

    for (const auto& mapping : copy_mapping) {
        const auto layer_ids = config_.layerIdsForGroup(mapping.tag);
        if (layer_ids.empty()) {
            continue;
        }
        const auto group_id = static_cast<int>(groupIdForTag(mapping.tag));
        RTP_LLM_CHECK_WITH_INFO(
            static_cast<size_t>(group_id) < group_block_pools_.size(), "missing block pool for group %d", group_id);
        const auto copy_type =
            BatchCopyParams::get_copy_type(group_block_pools_[static_cast<size_t>(group_id)]->where(),
                                           group_block_pools_[static_cast<size_t>(group_id)]->where());

        for (int layer_id : layer_ids) {
            const auto&  physical_group      = config_.physicalGroupForLayer(layer_id, mapping.tag);
            const size_t kv_block_size_bytes = physical_group.kvBlockStrideBytes();
            const size_t scale_block_bytes   = physical_group.kvScaleStrideBytes();
            auto         src_addr_info =
                kv_cache_groups_[static_cast<size_t>(group_id)]->convertIndexToAddr(layer_id, mapping.src);
            auto dst_addr_info =
                kv_cache_groups_[static_cast<size_t>(group_id)]->convertIndexToAddr(layer_id, mapping.dst);

            if (!src_addr_info.kv_addr || !dst_addr_info.kv_addr) {
                RTP_LLM_LOG_ERROR("Failed to get block address for pool %s(group %d) layer %d, src_block %d, "
                                  "dst_block %d",
                                  group_block_pools_[static_cast<size_t>(group_id)]->poolName().c_str(),
                                  group_id,
                                  layer_id,
                                  mapping.src,
                                  mapping.dst);
                continue;
            }

            copy_params.add(dst_addr_info.kv_addr, src_addr_info.kv_addr, kv_block_size_bytes, copy_type);

            if (scale_block_bytes > 0 && src_addr_info.kv_scale_addr && dst_addr_info.kv_scale_addr) {
                copy_params.add(dst_addr_info.kv_scale_addr, src_addr_info.kv_scale_addr, scale_block_bytes, copy_type);
            }
        }
    }

    execBatchCopy(copy_params);
}

size_t CoordinatorCacheManager::freeBlocksNum() const {
    size_t total = 0;
    for (const auto& pool : group_block_pools_) {
        total += pool->freeBlocksNum();
    }
    return total;
}

size_t CoordinatorCacheManager::availableBlocksNum() const {
    size_t total = 0;
    for (const auto& pool : group_block_pools_) {
        if (pool) {
            total += pool->availableBlocksNum();
        }
    }
    return total;
}

size_t CoordinatorCacheManager::minTokenCapacity(bool use_available_blocks, bool full_groups_only) const {
    if (group_block_pools_.empty()) {
        return 0;
    }

    auto calculate = [&](bool only_full_groups) {
        size_t      min_tokens = std::numeric_limits<size_t>::max();
        bool        saw_group  = false;
        const auto& groups     = config_.topology().groups();
        for (size_t group_id = 0; group_id < group_block_pools_.size(); ++group_id) {
            if (only_full_groups && groups[group_id].policy.group_type != CacheGroupType::FULL) {
                continue;
            }
            if (!group_block_pools_[group_id]) {
                continue;
            }
            saw_group        = true;
            const auto block = use_available_blocks ? group_block_pools_[group_id]->availableBlocksNum() :
                                                      group_block_pools_[group_id]->totalBlocksNum();
            min_tokens       = std::min(min_tokens, block * logicalSeqSizePerBlockForCapacity(groups[group_id].tag));
        }
        return std::make_pair(saw_group, min_tokens);
    };

    if (full_groups_only) {
        const auto [saw_full_group, min_tokens] = calculate(/*only_full_groups=*/true);
        if (saw_full_group) {
            return min_tokens;
        }
    }

    const auto [saw_group, min_tokens] = calculate(/*only_full_groups=*/false);
    return saw_group ? min_tokens : 0;
}

size_t CoordinatorCacheManager::availableTokensNum() const {
    return minTokenCapacity(/*use_available_blocks=*/true, /*full_groups_only=*/true);
}

size_t CoordinatorCacheManager::totalTokensNum() const {
    return minTokenCapacity(/*use_available_blocks=*/false, /*full_groups_only=*/true);
}

size_t CoordinatorCacheManager::totalBlocksNum() const {
    size_t total = 0;
    for (const auto& pool : group_block_pools_) {
        total += pool->totalBlocksNum();
    }
    return total;
}

size_t CoordinatorCacheManager::maxAvailableTokensNum() const {
    return minTokenCapacity(/*use_available_blocks=*/false, /*full_groups_only=*/true);
}

size_t CoordinatorCacheManager::minTokenCapacityForRank(size_t dp_rank, bool full_groups_only) const {
    if (group_block_pools_.empty()) {
        return 0;
    }
    auto calculate = [&](bool only_full_groups) {
        size_t      min_tokens = std::numeric_limits<size_t>::max();
        bool        saw_group  = false;
        const auto& groups     = config_.topology().groups();
        for (size_t group_id = 0; group_id < group_block_pools_.size(); ++group_id) {
            if (only_full_groups && groups[group_id].policy.group_type != CacheGroupType::FULL) {
                continue;
            }
            if (!group_block_pools_[group_id]) {
                continue;
            }
            saw_group        = true;
            const auto block = group_block_pools_[group_id]->totalBlocksNumForRank(dp_rank);
            min_tokens       = std::min(min_tokens, block * logicalSeqSizePerBlockForCapacity(groups[group_id].tag));
        }
        return std::make_pair(saw_group, min_tokens);
    };

    if (full_groups_only) {
        const auto [saw_full_group, min_tokens] = calculate(/*only_full_groups=*/true);
        if (saw_full_group) {
            return min_tokens;
        }
    }

    const auto [saw_group, min_tokens] = calculate(/*only_full_groups=*/false);
    return saw_group ? min_tokens : 0;
}

size_t CoordinatorCacheManager::maxAvailableTokensNumForRank(int dp_rank) const {
    if (num_dp_ranks_ <= 1 || dp_rank < 0) {
        return maxAvailableTokensNum();
    }
    RTP_LLM_CHECK_WITH_INFO(static_cast<size_t>(dp_rank) < num_dp_ranks_,
                            "invalid dp_rank=%d >= %zu",
                            dp_rank,
                            num_dp_ranks_);
    return minTokenCapacityForRank(static_cast<size_t>(dp_rank), /*full_groups_only=*/true);
}

KVCacheTokenCapacity CoordinatorCacheManager::tokenCapacity(size_t default_seq_size_per_block) const {
    (void)default_seq_size_per_block;
    // Tail-sparse groups (LINEAR/SWA) do not retain one block per sequence
    // block, so their pool size is not a token-length capacity. Keep the
    // status response aligned with scheduler admission and cache metrics.
    return {totalTokensNum(), availableTokensNum()};
}

size_t CoordinatorCacheManager::reserveBlocksForPoolMetrics(size_t pool_index) const {
    return reserveBlocksForPool(pool_index);
}

void CoordinatorCacheManager::regUserMr(size_t model_id, std::shared_ptr<CacheStore> cache_store) {
    for (auto& pool : group_block_pools_) {
        pool->regUserMr(model_id, cache_store);
    }
}

int64_t CoordinatorCacheManager::getMrCostTimeMs() const {
    int64_t total = 0;
    for (const auto& pool : group_block_pools_) {
        total += pool->getMrCostTimeMs();
    }
    return total;
}

size_t CoordinatorCacheManager::totalReservableFreeBlocks() const {
    size_t      total  = 0;
    const auto& groups = config_.topology().groups();
    for (size_t group_id = 0; group_id < group_block_pools_.size(); ++group_id) {
        if (!group_block_pools_[group_id] || group_id >= kv_cache_groups_.size() || !kv_cache_groups_[group_id]
            || !kv_cache_groups_[group_id]->isReservable() || groups[group_id].policy.explicit_block_num > 0) {
            continue;
        }
        total += group_block_pools_[group_id]->freeBlocksNum();
    }
    return total;
}

size_t CoordinatorCacheManager::reservableFreeBlocksNum() const {
    return totalReservableFreeBlocks();
}

size_t CoordinatorCacheManager::reserveBlocksForPool(size_t group_id) const {
    const auto& groups = config_.topology().groups();
    if (group_id >= group_block_pools_.size() || group_id >= kv_cache_groups_.size() || !group_block_pools_[group_id]
        || !kv_cache_groups_[group_id] || !kv_cache_groups_[group_id]->isReservable()
        || groups[group_id].policy.explicit_block_num > 0) {
        return 0;
    }

    size_t total_reservable_blocks = 0;
    for (size_t current_group_id = 0; current_group_id < group_block_pools_.size(); ++current_group_id) {
        if (!group_block_pools_[current_group_id] || current_group_id >= kv_cache_groups_.size()
            || !kv_cache_groups_[current_group_id] || !kv_cache_groups_[current_group_id]->isReservable()
            || groups[current_group_id].policy.explicit_block_num > 0) {
            continue;
        }
        total_reservable_blocks += group_block_pools_[current_group_id]->totalBlocksNum();
    }
    return total_reservable_blocks == 0 ?
               0 :
               reserveBlocksNum() * group_block_pools_[group_id]->totalBlocksNum() / total_reservable_blocks;
}

MallocStatus CoordinatorCacheManager::evaluateInitCapacity(const MallocInfo& malloc_info,
                                                           size_t            reserve_blocks,
                                                           InitCapacityMode  mode) const {
    return evaluateInitCapacityImpl(malloc_info, reserve_blocks, mode, nullptr);
}

MallocStatus
CoordinatorCacheManager::evaluateInitCapacityImpl(const MallocInfo&                     malloc_info,
                                                  size_t                                reserve_blocks,
                                                  InitCapacityMode                      mode,
                                                  const std::vector<RequiredPositions>* required_positions) const {
    if (!malloc_info.batch_kv_cache_resource || !malloc_info.complete_token_ids) {
        return MallocStatus::NONE;
    }
    RTP_LLM_CHECK_WITH_INFO(required_positions == nullptr || required_positions->size() == kv_cache_groups_.size(),
                            "prepared load group count mismatch: required_positions=%zu groups=%zu",
                            required_positions == nullptr ? 0 : required_positions->size(),
                            kv_cache_groups_.size());
    const auto& cp_mapper          = cp_slot_mapper_;
    const int   batch_size         = malloc_info.batch_kv_cache_resource->batchSize();
    const int   total_seq_len      = malloc_info.complete_token_ids->totalSeqLength();
    const int   raw_common_seq_len = std::min(malloc_info.complete_token_ids->commonSeqLength(), total_seq_len);
    const int   raw_seq_len        = malloc_info.complete_token_ids->seqLength();
    const int   reserve_step       = malloc_info.complete_token_ids->getReserveStep();

    const bool   rank_scoped = num_dp_ranks_ > 1 && malloc_info.dp_rank >= 0;
    const size_t dp_rank     = rank_scoped ? static_cast<size_t>(malloc_info.dp_rank) : 0;

    size_t total_reservable_blocks = 0;
    {
        const auto& groups = config_.topology().groups();
        for (size_t group_id = 0; group_id < group_block_pools_.size(); ++group_id) {
            if (!group_block_pools_[group_id] || group_id >= kv_cache_groups_.size() || !kv_cache_groups_[group_id]
                || !kv_cache_groups_[group_id]->isReservable() || groups[group_id].policy.explicit_block_num > 0) {
                continue;
            }
            total_reservable_blocks += rank_scoped ? group_block_pools_[group_id]->totalBlocksNumForRank(dp_rank) :
                                                     group_block_pools_[group_id]->totalBlocksNum();
        }
    }

    MallocStatus            status = MallocStatus::NONE;
    const RequiredPositions no_required_positions;
    const auto&             topology_groups = config_.topology().groups();
    for (int group_id = 0; group_id < static_cast<int>(kv_cache_groups_.size()); ++group_id) {
        const size_t group_index            = static_cast<size_t>(group_id);
        const auto&  tag                    = topology_groups[group_index].tag;
        const int    group_common_seq       = cpEffectiveSeqLenForReserve(cp_mapper, config_, tag, raw_common_seq_len);
        const int    group_seq_len          = cpEffectiveSeqLenForReserve(cp_mapper, config_, tag, raw_seq_len);
        const bool   reuse_enabled              = reuseEnabledForGroup(malloc_info, config_, tag);
        const int    group_reuse_blocks_len = malloc_info.batch_kv_cache_resource->blocksNum(0, tag);
        const int    effective_reuse_blocks_len = reuse_enabled ? group_reuse_blocks_len : 0;
        const auto&  base_required_positions =
            required_positions == nullptr ? no_required_positions : (*required_positions)[group_index];
        const int group_reserve = config_.isLinearReplayGroup(group_id) ? 0 : reserve_step;
        const auto group_required_positions =
            chunkRequiredPositions(malloc_info, *kv_cache_groups_[group_index], group_reserve, base_required_positions);
        const auto need = kv_cache_groups_[group_index]->getNeedBlocks(
            group_common_seq,
            group_seq_len,
            group_reserve,
            effective_reuse_blocks_len,
            reuse_enabled,
            group_required_positions,
            malloc_info.batch_kv_cache_resource->cacheResource(0).blockIds(tag).reclaimedPrefixBlocks());
        const int    need_blocks    = need.common_blocks + batch_size * need.extra_blocks;
        const size_t planned_blocks = static_cast<size_t>(std::max(need_blocks, 0));

        const auto&  pool         = group_block_pools_[group_index];
        const size_t total_blocks = rank_scoped ? pool->totalBlocksNumForRank(dp_rank) : pool->totalBlocksNum();
        const auto   demand       = initBlockDemand(malloc_info, planned_blocks, tag, reuse_enabled);
        const size_t group_reserve_blocks =
            (!kv_cache_groups_[group_index]->isReservable()
             || topology_groups[group_index].policy.explicit_block_num > 0 || total_reservable_blocks == 0) ?
                0 :
                reserve_blocks * total_blocks / total_reservable_blocks;

        if (demand.retained_blocks > total_blocks || planned_blocks > total_blocks - demand.retained_blocks
            || group_reserve_blocks > total_blocks - demand.retained_blocks - planned_blocks) {
            if (malloc_info.verbose) {
                RTP_LLM_LOG_INFO("HybridPool initMalloc permanently rejected: request_id=%ld pool_name=%s "
                                 "group=%d tag=%s retained_blocks=%zu planned_blocks=%zu total_blocks=%zu "
                                 "reserve_blocks=%zu group_reserve_blocks=%zu",
                                 malloc_info.request_id,
                                 pool->poolName().c_str(),
                                 group_id,
                                 topology_groups[group_index].tag.c_str(),
                                 demand.retained_blocks,
                                 planned_blocks,
                                 total_blocks,
                                 reserve_blocks,
                                 group_reserve_blocks);
            }
            return MallocStatus::PERMANENT_RESOURCE_EXHAUSTED;
        }

        if (mode != InitCapacityMode::TOTAL_AND_AVAILABLE || status != MallocStatus::NONE) {
            continue;
        }

        const size_t required_free_blocks = demand.additional_blocks + group_reserve_blocks;
        size_t       free_blocks = rank_scoped ? pool->freeBlocksNumForRank(dp_rank) : pool->freeBlocksNum();
        if (free_blocks < required_free_blocks
            && required_free_blocks <= static_cast<size_t>(std::numeric_limits<int>::max())) {
            (void)kv_cache_groups_[group_index]->ensureFreeBlocks(static_cast<int>(required_free_blocks), dp_rank);
            free_blocks = rank_scoped ? pool->freeBlocksNumForRank(dp_rank) : pool->freeBlocksNum();
        }
        if (free_blocks < required_free_blocks) {
            if (malloc_info.verbose) {
                RTP_LLM_LOG_INFO("HybridPool initMalloc rejected by reserve blocks: request_id=%ld pool_name=%s "
                                 "group=%d need_blocks=%zu total_blocks=%zu free_blocks=%zu "
                                 "reserve_blocks=%zu group_reserve_blocks=%zu",
                                 malloc_info.request_id,
                                 pool->poolName().c_str(),
                                 group_id,
                                 demand.additional_blocks,
                                 total_blocks,
                                 free_blocks,
                                 reserve_blocks,
                                 group_reserve_blocks);
            }
            // Keep scanning: a later pool may turn this into a permanent verdict.
            status = MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED;
        }
    }
    return status;
}

bool CoordinatorCacheManager::hasAvailableBlocksForReserve(const MallocInfo& malloc_info, size_t reserve_blocks) const {
    return evaluateInitCapacity(malloc_info, reserve_blocks, InitCapacityMode::TOTAL_AND_AVAILABLE)
           == MallocStatus::NONE;
}

MallocStatus CoordinatorCacheManager::evaluatePreparedInitCapacity(const MallocInfo&      malloc_info,
                                                                   size_t                 reserve_blocks,
                                                                   const PreparedKVCache& prepared,
                                                                   bool                   has_load_context) const {
    if (reserve_blocks == 0 && !has_load_context) {
        return MallocStatus::NONE;
    }
    if (!has_load_context) {
        return evaluateInitCapacity(malloc_info, reserve_blocks, InitCapacityMode::TOTAL_AND_AVAILABLE);
    }
    return evaluateInitCapacityImpl(
        malloc_info, reserve_blocks, InitCapacityMode::TOTAL_AND_AVAILABLE, &prepared.required_positions);
}

void CoordinatorCacheManager::logMallocFailure(const MallocInfo& malloc_info,
                                               const char*       phase,
                                               int               failed_batch,
                                               int               failed_group,
                                               bool              incremental,
                                               int               failed_need_blocks) const {
    if (!malloc_info.verbose || !malloc_info.batch_kv_cache_resource || !malloc_info.complete_token_ids) {
        return;
    }

    const auto& resource       = malloc_info.batch_kv_cache_resource;
    const auto& cp_mapper      = cp_slot_mapper_;
    const int   batch_size     = resource->batchSize();
    const int   raw_seq_len    = incremental ? malloc_info.incrSeqLen() : malloc_info.complete_token_ids->seqLength();
    const int   raw_common_len = std::min(malloc_info.complete_token_ids->commonSeqLength(), raw_seq_len);
    const int   total_seq_len  = malloc_info.complete_token_ids->totalSeqLength();
    const int   request_reserve_step = malloc_info.complete_token_ids->getReserveStep();
    const bool  reserve_admission    = !incremental && failed_group < 0;
    const int   reserve_step         = incremental || reserve_admission ? request_reserve_step : 0;
    const int   planning_raw_seq_len = !incremental && !reserve_admission ? raw_common_len : raw_seq_len;
    const auto  reserve_blocks       = reserveBlocksNum();

    RTP_LLM_LOG_WARNING(
        "CoordinatorCacheManager malloc failure: error_code=602 request_id=%ld phase=%s failed_batch=%d "
        "failed_group=%d incremental=%d batch_size=%d seq_len=%d common_seq_len=%d total_seq_len=%d "
        "planning_seq_len=%d request_reserve_step=%d planning_reserve_step=%d "
        "failed_need_blocks=%d reserve_blocks=%zu snapshot=best_effort_at_failure",
        malloc_info.request_id,
        phase,
        failed_batch,
        failed_group,
        incremental,
        batch_size,
        raw_seq_len,
        raw_common_len,
        total_seq_len,
        planning_raw_seq_len,
        request_reserve_step,
        reserve_step,
        failed_need_blocks,
        reserve_blocks);

    const auto& topology_groups = config_.topology().groups();
    for (int gid = 0; gid < static_cast<int>(kv_cache_groups_.size()); ++gid) {
        const size_t group_index   = static_cast<size_t>(gid);
        const auto&  group         = topology_groups[group_index];
        const auto   group_type    = group.policy.group_type;
        const int    group_seq_len = cpEffectiveSeqLenForReserve(cp_mapper, config_, group.tag, planning_raw_seq_len);

        int    need_blocks          = 0;
        int    need_slots           = 0;
        size_t current_slots        = 0;
        size_t current_valid_blocks = 0;
        for (int batch_id = 0; batch_id < batch_size; ++batch_id) {
            const auto& blocks = resource->blocks(batch_id, group.tag);
            current_slots += blocks.size();
            current_valid_blocks += static_cast<size_t>(std::count_if(
                blocks.begin(), blocks.end(), [](auto block) { return !isNullBlockIdx(block) && block > 0; }));
            need_slots += kv_cache_groups_[group_index]->needBlocksNum(
                group_seq_len, static_cast<int>(blocks.size()), config_.isLinearReplayGroup(gid) ? 0 : reserve_step);
        }
        if (incremental) {
            // Dense groups materialize every logical slot. Sparse groups
            // (LINEAR / SWA) skip slots, so their exact physical request is the
            // value the group allocator reported immediately before this snapshot.
            need_blocks = kv_cache_groups_[group_index]->hasSparseSlots() ? -1 : need_slots;
        } else if (!reserve_admission && gid < failed_group) {
            // These groups already completed their initial allocation before
            // a later group failed.
            need_blocks = 0;
            need_slots  = 0;
        } else {
            const int  group_common_len = cpEffectiveSeqLenForReserve(cp_mapper, config_, group.tag, raw_common_len);
            const bool group_reuse      = reuseEnabledForGroup(malloc_info, config_, group.tag);
            const int  reuse_blocks_len = group_reuse ? resource->blocksNum(0, group.tag) : 0;
            const auto need = kv_cache_groups_[group_index]->getNeedBlocks(group_common_len,
                                                                          group_seq_len,
                                                                          config_.isLinearReplayGroup(gid) ? 0 : reserve_step,
                                                                          reuse_blocks_len,
                                                                          group_reuse);
            need_blocks = need.common_blocks + batch_size * need.extra_blocks;
        }
        if (gid == failed_group && failed_need_blocks >= 0) {
            need_blocks = failed_need_blocks;
        }

        const auto&     pool        = group_block_pools_[group_index];
        const bool      rank_scoped = num_dp_ranks_ > 1 && malloc_info.dp_rank >= 0;
        const size_t    dp_rank     = rank_scoped ? static_cast<size_t>(malloc_info.dp_rank) : 0;
        const size_t    free_blocks = rank_scoped ? pool->freeBlocksNumForRank(dp_rank) : pool->freeBlocksNum();
        const size_t    total_blocks = rank_scoped ? pool->totalBlocksNumForRank(dp_rank) : pool->totalBlocksNum();
        const size_t    group_reserve      = reserve_admission ? reserveBlocksForPool(group_index) : 0;
        const long long required_available = need_blocks < 0 ? -1 : static_cast<long long>(need_blocks + group_reserve);
        const long long shortfall =
            required_available < 0 ? -1 : std::max(required_available - static_cast<long long>(free_blocks), 0LL);

        RTP_LLM_LOG_WARNING(
            "CoordinatorCacheManager malloc failure pool: error_code=602 request_id=%ld gid=%d pool_name=%s "
            "group_type=%s tag=%s failed=%d need_blocks=%d need_slots=%d "
            "group_reserve_blocks=%zu required_available_blocks=%lld shortfall_blocks=%lld "
            "current_slots=%zu "
            "current_valid_blocks=%zu total_blocks=%zu free_blocks=%zu "
            "request_ref_blocks=%zu remote_connector_ref_blocks=%zu pd_connector_ref_blocks=%zu "
            "block_cache_ref_blocks=%zu load_ref_blocks=%zu "
            "layer_count=%zu block_bytes=%zu seq_size_per_block=%zu",
            malloc_info.request_id,
            gid,
            pool->poolName().c_str(),
            cacheGroupTypeName(group_type),
            group.tag.c_str(),
            gid == failed_group,
            need_blocks,
            need_slots,
            group_reserve,
            required_available,
            shortfall,
            current_slots,
            current_valid_blocks,
            total_blocks,
            free_blocks,
            pool->referencedBlocksNum(),
            pool->referencedBlocksNum(DeviceBlockRefType::REMOTE_CONNECTOR),
            pool->referencedBlocksNum(DeviceBlockRefType::PD_CONNECTOR),
            pool->referencedBlocksNum(BlockTreeRefType::CACHE),
            pool->referencedBlocksNum(BlockTreeRefType::LOAD),
            config_.layerIdsForGroup(group.tag).size(),
            config_.blockSizeBytesForGroup(group.tag),
            group.seqSizePerBlock());
    }
}

}  // namespace rtp_llm
