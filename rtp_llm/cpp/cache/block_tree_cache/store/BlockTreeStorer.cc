#include "rtp_llm/cpp/cache/block_tree_cache/store/BlockTreeStorer.h"

#include <utility>

#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

BlockTreeStorer::BlockTreeStorer(BlockTree*                      tree,
                                 BlockTreeEvictor&               evictor,
                                 BlockTreeCacheMetricsReporter&  metrics_reporter,
                                 std::shared_ptr<StorageBackend> storage_backend,
                                 SettledFn                       settled):
    tree_(tree),
    evictor_(evictor),
    metrics_reporter_(metrics_reporter),
    storage_backend_(std::move(storage_backend)),
    settled_(std::move(settled)) {}

StorageWriteTask BlockTreeStorer::storeLocked(const CacheKeysType&                              cache_keys,
                                              const std::vector<std::vector<GroupSetResource>>& resources,
                                              Tier                                              target_tier,
                                              bool                                              is_resident,
                                              size_t&                                           resident_prefix_length,
                                              std::optional<int64_t>                            request_id,
                                              size_t                                            remote_reuse_begin,
                                              size_t                                            remote_reuse_end,
                                              const std::vector<CacheBlockOrigin>& block_origins) {
    resident_prefix_length = 0;
    RTP_LLM_CHECK_WITH_INFO(target_tier == Tier::DEVICE, "unsupported store target tier: %s", tierName(target_tier));
    publishDeviceLocked(cache_keys, resources, is_resident, resident_prefix_length, block_origins);
    if (!storage_backend_) {
        return {};
    }
    return storage_backend_->prepareWrite(
        makeStorageRequest(cache_keys, resources, request_id, remote_reuse_begin, remote_reuse_end, block_origins));
}

void BlockTreeStorer::publishDeviceLocked(const CacheKeysType&                              cache_keys,
                                          const std::vector<std::vector<GroupSetResource>>& resources,
                                          bool                                              is_resident,
                                          size_t&                                           resident_prefix_length,
                                          const std::vector<CacheBlockOrigin>& block_origins) {
    const auto insert_result = tree_->insertNode(cache_keys, resources, false, is_resident, block_origins);
    if (insert_result.hard_stop) {
        metrics_reporter_.reportInsertHardStop();
    }
    const bool resources_inserted = !insert_result.inserted_nodes.empty() || !insert_result.adopted_nodes.empty();
    if (resources_inserted || !insert_result.newly_resident_nodes.empty()) {
        evictor_.onInserted(insert_result);
    }
    if (resources_inserted) {
        settled_(true);
    }
    resident_prefix_length = insert_result.resident_prefix_length;
}

StorageRequest BlockTreeStorer::makeStorageRequest(const CacheKeysType&                              cache_keys,
                                                   const std::vector<std::vector<GroupSetResource>>& resources,
                                                   const std::optional<int64_t>&                     request_id,
                                                   size_t                                            remote_reuse_begin,
                                                   size_t remote_reuse_end,
                                                   const std::vector<CacheBlockOrigin>& block_origins) const {
    RTP_LLM_CHECK(remote_reuse_begin <= remote_reuse_end && remote_reuse_end <= cache_keys.size());
    const size_t key_count = cache_keys.size() - (remote_reuse_end - remote_reuse_begin);
    auto         keys      = std::make_shared<CacheKeysType>();
    keys->reserve(key_count);
    keys->insert(keys->end(), cache_keys.begin(), cache_keys.begin() + remote_reuse_begin);
    keys->insert(keys->end(), cache_keys.begin() + remote_reuse_end, cache_keys.end());
    StorageRequest request{std::move(keys), std::vector<std::vector<StorageBlockHandle>>(key_count)};
    request.request_id = request_id;
    request.block_origins.reserve(key_count);
    size_t output      = 0;
    for (size_t key_index = 0; key_index < resources.size(); ++key_index) {
        if (key_index >= remote_reuse_begin && key_index < remote_reuse_end) {
            continue;
        }
        request.block_origins.push_back(key_index < block_origins.size() ? block_origins[key_index] :
                                                                           CacheBlockOrigin::Unknown);
        auto& key_handles = request.handles[output++];
        for (size_t group_set = 0; group_set < tree_->groupSets().size(); ++group_set) {
            const auto& resource = resources[key_index][group_set];
            if (!resource.hasCompleteDeviceValue()) {
                continue;
            }
            const auto& group = *tree_->groupSets()[group_set];
            appendDeviceGroup(key_handles, group.groupTags().data(), resource.device_blocks.data(),
                              group.groupTags().size());
        }
    }
    return request;
}

void BlockTreeStorer::appendDeviceGroup(std::vector<StorageBlockHandle>& handles,
                                        const std::string* tags, const BlockIdxType* blocks, size_t count) {
    for (size_t member = 0; member < count; ++member)
        handles.push_back({tags[member], blocks[member]});
}

}  // namespace rtp_llm
