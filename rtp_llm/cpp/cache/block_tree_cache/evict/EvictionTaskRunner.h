#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionTask.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"

namespace rtp_llm {

class BlockTransferDispatcher;
class CacheObserver;
class BlockTreeTaskPool;
class EvictionTaskRunner {
public:
    EvictionTaskRunner(const std::vector<GroupSetPtr>& group_sets,
                       const BlockTransferDispatcher*  transfer_dispatcher,
                       BlockTreeTaskPool*              task_pool,
                       CacheObserver&  metrics_reporter);

    bool submit(std::shared_ptr<const EvictionTransferTask> task, std::function<void(bool)> on_done,
                std::function<void()> run_remote = {}) const;

private:
    void run(std::shared_ptr<const EvictionTransferTask> task, std::function<void(bool)> on_done) const;

    const std::vector<GroupSetPtr>& group_sets_;
    const BlockTransferDispatcher*  transfer_dispatcher_{nullptr};
    BlockTreeTaskPool*              task_pool_;
    CacheObserver&  metrics_reporter_;
};

}  // namespace rtp_llm
