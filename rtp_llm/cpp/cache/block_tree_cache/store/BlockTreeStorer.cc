#include "rtp_llm/cpp/cache/block_tree_cache/store/BlockTreeStorer.h"

#include <atomic>
#include <unordered_map>
#include <utility>

#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {
namespace {

struct PreOffloadHookRegistry {
    std::mutex                                          mutex;
    uint64_t                                            next_id = 1;
    std::unordered_map<uint64_t, BlockTreeStorer::PreOffloadHook> hooks;
    std::atomic<size_t>                                 count{0};
};

PreOffloadHookRegistry& preOffloadRegistry() {
    static auto* registry = new PreOffloadHookRegistry();
    return *registry;
}

bool treeHasLinearGroup(const BlockTree* tree) {
    if (tree == nullptr) {
        return false;
    }
    for (const auto& group_set : tree->groupSets()) {
        if (group_set && group_set->groupType() == CacheGroupType::LINEAR) {
            return true;
        }
    }
    return false;
}

}  // namespace

BlockTreeStorer::BlockTreeStorer(BlockTree*                      tree,
                                 BlockTreeEvictor&               evictor,
                                 BlockTreeCacheMetricsReporter&  metrics_reporter,
                                 std::shared_ptr<StorageBackend> storage_backend,
                                 std::function<void()>           schedule_capacity_check):
    tree_(tree),
    evictor_(evictor),
    metrics_reporter_(metrics_reporter),
    storage_backend_(std::move(storage_backend)),
    schedule_capacity_check_(std::move(schedule_capacity_check)),
    has_linear_group_(treeHasLinearGroup(tree)) {}

uint64_t BlockTreeStorer::registerPreOffloadHook(PreOffloadHook hook) {
    if (!hook) {
        return 0;
    }
    auto&                       reg = preOffloadRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    const uint64_t              handle = reg.next_id++;
    reg.hooks.emplace(handle, std::move(hook));
    reg.count.store(reg.hooks.size(), std::memory_order_release);
    return handle;
}

void BlockTreeStorer::unregisterPreOffloadHook(uint64_t handle) {
    if (handle == 0) {
        return;
    }
    auto&                       reg = preOffloadRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    if (reg.hooks.erase(handle) > 0) {
        reg.count.store(reg.hooks.size(), std::memory_order_release);
    }
}

void BlockTreeStorer::setPreOffloadHook(PreOffloadHook hook) {
    std::lock_guard<std::mutex> lock(pre_offload_hook_mutex_);
    pre_offload_hook_ = std::move(hook);
}

void BlockTreeStorer::invokePreOffloadHooks() {
    PreOffloadHook local_hook;
    {
        std::lock_guard<std::mutex> lock(pre_offload_hook_mutex_);
        local_hook = pre_offload_hook_;
    }
    if (local_hook) {
        local_hook();
    }

    auto& reg = preOffloadRegistry();
    if (reg.count.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::vector<PreOffloadHook> snapshot;
    {
        std::lock_guard<std::mutex> lock(reg.mutex);
        snapshot.reserve(reg.hooks.size());
        for (const auto& [_, hook] : reg.hooks) {
            if (hook) {
                snapshot.push_back(hook);
            }
        }
    }
    for (const auto& hook : snapshot) {
        hook();
    }
}

StorageWriteTask BlockTreeStorer::storeLocked(const CacheKeysType&                              cache_keys,
                                              const std::vector<std::vector<GroupSetResource>>& resources,
                                              Tier                                              target_tier,
                                              bool                                              is_resident,
                                              size_t&                                           resident_prefix_length,
                                              std::optional<int64_t>                            request_id,
                                              size_t                                            remote_reuse_begin,
                                              size_t                                            remote_reuse_end) {
    resident_prefix_length = 0;
    RTP_LLM_CHECK_WITH_INFO(target_tier == Tier::DEVICE, "unsupported store target tier: %s", tierName(target_tier));
    if (has_linear_group_) {
        invokePreOffloadHooks();
    }
    publishDeviceLocked(cache_keys, resources, is_resident, resident_prefix_length);
    return storage_backend_ ? storage_backend_->prepareWrite(makeStorageRequest(
                                  cache_keys, resources, request_id, remote_reuse_begin, remote_reuse_end)) :
                              StorageWriteTask{};
}

void BlockTreeStorer::publishDeviceLocked(const CacheKeysType&                              cache_keys,
                                          const std::vector<std::vector<GroupSetResource>>& resources,
                                          bool                                              is_resident,
                                          size_t&                                           resident_prefix_length) {
    const BlockTreeInsertResult insert_result =
        tree_->insertNode(cache_keys,
                          resources,
                          /*collect_path=*/false,
                          is_resident,
                          /*protect_incoming_linear_nodes=*/storage_backend_ != nullptr);
    if (insert_result.hard_stop) {
        metrics_reporter_.reportInsertHardStop();
    }
    const bool resources_inserted = !insert_result.inserted_nodes.empty() || !insert_result.adopted_nodes.empty();
    if (resources_inserted || !insert_result.newly_resident_nodes.empty()
        || !insert_result.replaced_candidates.empty()) {
        evictor_.onInserted(insert_result);
    }
    if (resources_inserted) {
        schedule_capacity_check_();
    }
    resident_prefix_length = insert_result.resident_prefix_length;
}

StorageRequest BlockTreeStorer::makeStorageRequest(const CacheKeysType&                              cache_keys,
                                                   const std::vector<std::vector<GroupSetResource>>& resources,
                                                   const std::optional<int64_t>&                     request_id,
                                                   size_t                                            remote_reuse_begin,
                                                   size_t remote_reuse_end) const {
    RTP_LLM_CHECK(remote_reuse_begin <= remote_reuse_end && remote_reuse_end <= cache_keys.size());
    const size_t key_count = cache_keys.size() - (remote_reuse_end - remote_reuse_begin);
    auto         keys      = std::make_shared<CacheKeysType>();
    keys->reserve(key_count);
    keys->insert(keys->end(), cache_keys.begin(), cache_keys.begin() + remote_reuse_begin);
    keys->insert(keys->end(), cache_keys.begin() + remote_reuse_end, cache_keys.end());
    StorageRequest request{std::move(keys), std::vector<std::vector<StorageBlockHandle>>(key_count)};
    request.request_id = request_id;
    size_t output      = 0;
    for (size_t key_index = 0; key_index < resources.size(); ++key_index) {
        if (key_index >= remote_reuse_begin && key_index < remote_reuse_end) {
            continue;
        }
        auto& key_handles = request.handles[output++];
        for (size_t group_set = 0; group_set < tree_->groupSets().size(); ++group_set) {
            const auto& resource = resources[key_index][group_set];
            if (!resource.hasCompleteDeviceValue()) {
                continue;
            }
            const auto& group = *tree_->groupSets()[group_set];
            for (size_t member = 0; member < group.groupTags().size(); ++member) {
                key_handles.push_back({group.groupTags()[member], resource.device_blocks[member]});
            }
        }
    }
    return request;
}

}  // namespace rtp_llm
