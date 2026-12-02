#include "BlockTreeCacheCOverlap.h"
#include "ScopeRollback.h"
#include "diagnostic/CacheDiagnostics.h"

namespace rtp_llm::c_api {
namespace {
bool done(const std::shared_ptr<LoadAsyncContext>& context) {
    return !context || context->done();
}
bool succeeded(const std::shared_ptr<LoadAsyncContext>& context) {
    return !context || context->success();
}
bool commitLane(const std::shared_ptr<LoadAsyncContext>& context) {
    if (!context) return true;
    try {
        return context->commit();
    } catch (const std::exception& error) {
        // A different lane may already own a submitted DMA. The request
        // must complete through the aggregate, never roll back in vLLM.
        BTC_LOG_ERROR("split load could not submit its lane: %s", error.what());
        context->onTaskFail();
        return false;
    }
}
}  // namespace

BoundOverlap::BoundOverlap(btc_cache& cache, uint64_t request, BlockTreeKeys keys, uint64_t ready, uint64_t local,
                           uint64_t recovery, std::vector<OverlapTarget> targets,
                           std::shared_ptr<LoadAsyncContext> local_load, std::shared_ptr<LoadAsyncContext> extension,
                           std::shared_ptr<HostPrefetchPreview> preview, Collect collect, std::shared_ptr<HostMatchContext> workflow):
    cache_(cache), request_(request), keys_(std::move(keys)), ready_(ready), local_(local), recovery_(recovery),
    targets_(std::move(targets)), local_load_(std::move(local_load)), extension_(std::move(extension)),
    preview_(std::move(preview)), collect_(std::move(collect)), workflow_(std::move(workflow)), local_only_(!collect_) {
    for (auto& target : targets_) {
        if (target.from_remote) {
            remote_targets_.emplace(std::make_pair(target.group, target.row), &target);
        }
    }
    // No B DMA exists yet. A caller may free its plan immediately after
    // binding, so keep these slots (and sparse fallback targets) ourselves.
    size_t pinned = 0;
    block_tree_cache_detail::ScopeRollback undo([&] {
        while (pinned) cache_.device->unreferenceRequestBlocks(targets_[--pinned].blocks);
    });
    for (const auto& target : targets_) {
        cache_.device->referenceRequestBlocks(target.blocks);
        ++pinned;
    }
    undo.dismiss();
}

BoundOverlap::~BoundOverlap() {
    for (const auto& target : targets_) {
        cache_.device->unreferenceRequestBlocks(target.blocks);
    }
}

void BoundOverlap::start() {
    // A rejected commit is terminal on the native context itself. Once one
    // lane is submitted the allocator must receive WAITING and settle once.
    commitLane(local_load_);
    commitLane(extension_);
}

bool BoundOverlap::startRemote(const std::shared_ptr<HostPrefetchMatch>& confirmed) {
    if (!confirmed) return false;
    for (const auto& entry : remote_targets_) {
        const auto& target = *entry.second;
        if (!cache_.groups[target.group].set->canPublishDevice(target.blocks)) return false;
    }
    auto context = workflow_->remoteCopy(*cache_.native, preview_, confirmed);
    if (!context) return false;
    const auto& descs = context->loadDescs();
    if (descs.size() != remote_targets_.size()) return false;
    for (size_t i = 0; i < descs.size(); ++i) {
        const auto& desc = descs[i];
        const auto found = remote_targets_.find({desc.group_set_id, desc.path_index});
        if (found == remote_targets_.end() || context->joinedLoads()[i] || desc.source_tier != Tier::HOST) {
            return false;
        }
        found->second->source_node = desc.node->identity;
        found->second->source_generation = desc.generation;
        context->setTargetBlocks(i, found->second->blocks);
    }
    remote_load_ = std::move(context);
    return commitLane(remote_load_);
}

bool BoundOverlap::advance() {
    const bool local_done = done(local_load_);
    if (local_done && !succeeded(local_load_)) {
        finish(false, false);
        return false;
    }
    if (local_only_) {
        if (local_done) finish(true, true);
        return false;
    }
    // Required R-only local positions have an independent copy context.
    const bool extra_done = done(extension_);
    const bool extra_failed = extra_done && !succeeded(extension_);
    if (collect_ && !extra_failed) {
        if (auto result = collect_()) {
            collect_ = {};
            try {
                remote_failed_ = !startRemote(*result);
            } catch (const std::exception& error) {
                BTC_LOG_ERROR("split load could not prepare its remote copy: %s", error.what());
                remote_failed_ = true;
            }
            preview_.reset();
            if (!remote_failed_) return true;
        }
    }
    // The H bytes decide when fallback can wake. Outstanding R-only
    // writes own disjoint slots, and retain their own native DMA references.
    if (!local_done) return false;
    if (extra_failed || remote_failed_ || (remote_load_ && done(remote_load_) && !succeeded(remote_load_))) {
        finish(false, true);
    } else if (extra_done && remote_load_ && done(remote_load_)) {
        finish(true, true);
    }
    return false;
}

void BoundOverlap::finish(bool recovery_ok, bool local_ok) {
    bool ready_ok = ready_ != 0;
    cache_.native->visitTreeLocked([&](const BlockTree& tree) {
        const auto path = tree.findNode(keys_);
        for (const auto& target : targets_) {
            if (target.row < path.size()) {
                const auto& value = path[target.row]->group_set_resources[target.group];
                const bool installed = value.hasCompleteDeviceValue() && value.device_blocks == target.blocks;
                // A second waiter can own a valid private copy. A FULL
                // successor may also finish before its predecessor is cached.
                // The transfer context validated its copy and all ranks; guard
                // its source identity against a subsequent invalidation.
                const bool private_copy = target.copied && target.source_node == path[target.row]->identity
                                          && target.source_generation == value.generation;
                if (!value.transfer_detached && (installed || private_copy)
                    && cache_.groups[target.group].set->canPublishDevice(target.blocks)) continue;
            }
            if (target.recovery) recovery_ok = false;
            if (target.local) local_ok = false;
            if (target.ready) ready_ok = false;
        }
    });
    const auto tokens = recovery_ok ? recovery_ : local_ok ? local_ : ready_ok ? ready_ : 0;
    const bool reusable = tokens || (recovery_ok && !recovery_);
    workflow_->resolved(tokens / cache_.key_tokens, reusable);
    finished_ = true;
}
}  // namespace rtp_llm::c_api
