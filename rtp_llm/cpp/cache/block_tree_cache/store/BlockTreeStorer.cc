#include "rtp_llm/cpp/cache/block_tree_cache/diagnostic/CacheDiagnostics.h"
#include "rtp_llm/cpp/cache/block_tree_cache/store/BlockTreeStorer.h"

#include <utility>
#include <type_traits>


namespace rtp_llm {

BlockTreeStorer::BlockTreeStorer(BlockTree*                      tree,
                                 BlockTreeEvictor&               evictor,
                                 CacheObserver&  metrics_reporter,
                                 std::shared_ptr<StorageBackend> storage_backend,
                                 SettledFn                       settled,
                                 bool                            write_remote_on_publish):
    tree_(tree),
    evictor_(evictor),
    metrics_reporter_(metrics_reporter),
    storage_backend_(std::move(storage_backend)),
    settled_(std::move(settled)),
    write_remote_on_publish_(write_remote_on_publish) {}

StorageWriteTask BlockTreeStorer::storeLocked(const CacheKeysType&                              cache_keys,
                                              const std::vector<std::vector<GroupSetResource>>& resources,
                                              Tier                                              target_tier,
                                              bool                                              is_resident,
                                              size_t&                                           resident_prefix_length,
                                              std::optional<int64_t>                            request_id,
                                              size_t                                            remote_reuse_begin,
                                              size_t                                            remote_reuse_end,
                                              const ReuseAccounting&                            accounting) {
    return storeLockedImpl(cache_keys, resources, target_tier, is_resident, resident_prefix_length,
                           request_id, remote_reuse_begin, remote_reuse_end, accounting);
}

StorageWriteTask BlockTreeStorer::storeLocked(const BlockTreeKeys& cache_keys,
                                              const std::vector<std::vector<GroupSetResource>>& resources,
                                              Tier target_tier,
                                              bool is_resident,
                                              size_t& resident_prefix_length,
                                              std::optional<int64_t> request_id,
                                              size_t remote_reuse_begin,
                                              size_t remote_reuse_end, const ReuseAccounting& accounting) {
    return storeLockedImpl(cache_keys, resources, target_tier, is_resident, resident_prefix_length,
                           request_id, remote_reuse_begin, remote_reuse_end, accounting);
}

template<class Keys>
StorageWriteTask BlockTreeStorer::storeLockedImpl(const Keys& cache_keys,
                                                  const std::vector<std::vector<GroupSetResource>>& resources,
                                                  Tier target_tier,
                                                  bool is_resident,
                                                  size_t& resident_prefix_length,
                                                  std::optional<int64_t> request_id,
                                                  size_t remote_reuse_begin,
                                                  size_t remote_reuse_end, const ReuseAccounting& accounting) {
    resident_prefix_length = 0;
    BTC_CHECK_WITH_INFO(target_tier == Tier::DEVICE || (std::is_same_v<Keys, BlockTreeKeys> && target_tier == Tier::HOST),
                        "unsupported store target tier: %s", tierName(target_tier));
    if constexpr (std::is_same_v<Keys, CacheKeysType>) {
        resident_prefix_length = publishDeviceLocked(cache_keys, resources, is_resident, false, accounting);
    } else {
        publishLocalLocked(cache_keys, resources, is_resident, resident_prefix_length);
    }
    return write_remote_on_publish_ && storage_backend_ && target_tier == Tier::DEVICE
               && storage_backend_->supportsWriteTier(Tier::DEVICE) ? storage_backend_->prepareWrite(makeStorageRequest(
                                  cache_keys, resources, request_id, remote_reuse_begin, remote_reuse_end)) :
                              StorageWriteTask{};
}

template<class Keys>
void BlockTreeStorer::publishLocalLocked(const Keys&                                        cache_keys,
                                          const std::vector<std::vector<GroupSetResource>>& resources,
                                          bool                                              is_resident,
                                          size_t&                                           resident_prefix_length) {
    const BlockTreeInsertResult insert_result = tree_->insertNode(cache_keys, resources, false, is_resident);
    recordInsert(insert_result);
    resident_prefix_length = insert_result.resident_prefix_length;
}

size_t BlockTreeStorer::publishDeviceLocked(const CacheKeysType&                              cache_keys,
                                            const std::vector<std::vector<GroupSetResource>>& resources,
                                            bool                                              is_resident,
                                            bool                                              is_writeback,
                                            const ReuseAccounting&                            accounting) {
    const auto insert_result =
        tree_->insertNode(cache_keys, resources, !accounting.unaccounted_blocks.empty(), is_resident, is_writeback);
    // A concurrent writeback can publish or recreate a node after this request's prefix match.
    for (const auto& match : accounting.unaccounted_blocks) {
        if (match.index >= insert_result.path.size()) {
            break;
        }
        auto& version = insert_result.path[match.index]->unaccounted_writeback_version;
        if (version == match.publication_version) {
            version = -1;
        }
    }
    recordInsert(insert_result);
    return insert_result.resident_prefix_length;
}

void BlockTreeStorer::recordInsert(const BlockTreeInsertResult& insert_result) {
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
}

template<class Keys>
StorageRequest BlockTreeStorer::makeStorageRequest(const Keys&                                       cache_keys,
                                                   const std::vector<std::vector<GroupSetResource>>& resources,
                                                   const std::optional<int64_t>&                     request_id,
                                                   size_t                                            remote_reuse_begin,
                                                   size_t remote_reuse_end) const {
    BTC_CHECK(remote_reuse_begin <= remote_reuse_end && remote_reuse_end <= cache_keys.size());
    const size_t key_count = cache_keys.size() - (remote_reuse_end - remote_reuse_begin);
    auto         keys      = std::make_shared<Keys>();
    keys->reserve(key_count);
    keys->insert(keys->end(), cache_keys.begin(), cache_keys.begin() + remote_reuse_begin);
    keys->insert(keys->end(), cache_keys.begin() + remote_reuse_end, cache_keys.end());
    StorageRequest request;
    if constexpr (std::is_same_v<Keys, CacheKeysType>) {
        request.keys = std::move(keys);
    } else {
        request.opaque_keys = std::move(keys);
    }
    request.handles.resize(key_count);
    request.request_id = request_id;
    size_t output      = 0;
    for (size_t key_index = 0; key_index < resources.size(); ++key_index) {
        if (key_index >= remote_reuse_begin && key_index < remote_reuse_end) {
            continue;
        }
        request.handles[output++] = deviceHandles(resources[key_index]);
    }
    return request;
}

StorageWriteTask BlockTreeStorer::preparePublishedWriteLocked(const CacheKeysType&          keys,
                                                              const std::vector<TreeNode*>& path) const {
    if (!storage_backend_) {
        return {};
    }
    StorageRequest request;
    request.keys = std::make_shared<CacheKeysType>(keys);
    request.handles.reserve(path.size());
    for (const auto* node : path) {
        request.handles.push_back(deviceHandles(node->group_set_resources));
    }
    return storage_backend_->prepareWrite(std::move(request));
}

std::vector<StorageBlockHandle> BlockTreeStorer::deviceHandles(const std::vector<GroupSetResource>& groups) const {
    std::vector<StorageBlockHandle> handles;
    for (size_t gid = 0; gid < tree_->groupSets().size(); ++gid) {
        const auto& resource = groups[gid];
        if (!resource.hasCompleteDeviceValue()) {
            continue;
        }
        const auto& tags = tree_->groupSets()[gid]->groupTags();
        for (size_t i = 0; i < tags.size(); ++i) {
            handles.push_back({tags[i], resource.device_blocks[i]});
        }
    }
    return handles;
}

}  // namespace rtp_llm
