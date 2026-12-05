#include "rtp_llm/cpp/cache/block_tree_cache/store/StoreTaskRunner.h"

#include <algorithm>
#include <exception>

#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheMetricsReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferStageState.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

namespace {

void retainStoreBlocks(StoreTaskRunner::Task& task, std::shared_ptr<IBlockPool> pool, BlockIdList blocks) {
    if (blocks.empty()) {
        return;
    }
    std::sort(blocks.begin(), blocks.end());
    auto& hold = task.store_holds.emplace_back(
        StoreTaskRunner::Task::PoolHold{std::move(pool), std::move(blocks)});
    try {
        hold.pool->incTreeRef(hold.sorted_blocks, BlockTreeRefType::STORE);
    } catch (...) {
        task.store_holds.pop_back();
        throw;
    }
}

}  // namespace

StoreTaskRunner::StoreTaskRunner(const std::vector<GroupSetPtr>& group_sets): group_sets_(group_sets) {}

bool StoreTaskRunner::prepareTask(Task& task, const std::vector<std::vector<GroupSetResource>>& resources) {
    for (size_t key_index = 0; key_index < task.cache_keys.size(); ++key_index) {
        for (size_t group_set_id = 0; group_set_id < group_sets_.size(); ++group_set_id) {
            const GroupSetResource& source = resources[key_index][group_set_id];
            if (source.device_blocks.empty()) {
                continue;
            }
            const auto& group_set = group_sets_[group_set_id];
            const auto& pools = group_set->devicePools();
            RTP_LLM_CHECK(pools.size() == source.device_blocks.size());
            for (size_t member = 0; member < pools.size(); ++member) {
                retainStoreBlocks(task, pools[member], {source.device_blocks[member]});
            }

            auto target_pool = task.target_tier == Tier::HOST ?
                std::static_pointer_cast<IBlockPool>(group_set->hostPool()) :
                std::static_pointer_cast<IBlockPool>(group_set->diskPool());
            auto& target_hold = task.store_holds.emplace_back(Task::PoolHold{std::move(target_pool), {}});
            auto targets = group_set->allocateBlocks(1, task.target_tier, BlockTreeRefType::STORE);
            if (!targets) {
                task.store_holds.pop_back();
                RTP_LLM_LOG_WARNING(
                    "store aborted: %s pool exhausted for group_set[%zu]", tierName(task.target_tier), group_set_id);
                return false;
            }
            const auto target_block = targets->front();
            target_hold.sorted_blocks = std::move(*targets);
            TransferDescriptor descriptor =
                task.target_tier == Tier::HOST ?
                    TransferDescriptor::deviceToHost(group_set_id, source.device_blocks, target_block) :
                    TransferDescriptor::deviceToDisk(group_set_id, source.device_blocks, target_block);
            descriptor.path_index = key_index;
            task.transfer_task.addDescriptor(std::move(descriptor));
        }
    }
    return true;
}

bool StoreTaskRunner::prepareServingSeal(Task& task,
                                         const std::vector<std::vector<GroupSetResource>>& resources,
                                         const ReserveHostPages& reserve) {
    task.serving_resources = resources;
    for (const auto& set : group_sets_) {
        const auto id = set->groupSetId();
        const bool host_source = set->group(set->groupTags().front()).policy.host_prefix_source;
        const auto& pools = set->devicePools();
        std::vector<BlockIdList> device(pools.size());
        BlockIdList host;
        size_t device_count = 0;
        for (const auto& row : resources) {
            const auto& resource = row[id];
            if (resource.hasCompleteDeviceValue()) {
                RTP_LLM_CHECK(pools.size() == resource.device_blocks.size());
                for (size_t member = 0; member < pools.size(); ++member) {
                    device[member].push_back(resource.device_blocks[member]);
                }
                ++device_count;
            } else if (resource.hasTier(Tier::HOST)) {
                host.push_back(resource.host_block);
            }
        }
        if (host_source && device_count != 0) {
            auto leases = reserve(id, device_count);
            if (!leases) {
                return false;
            }
            auto& destinations = task.host_destinations.emplace_back(std::move(*leases));
            size_t index = 0;
            for (size_t key = 0; key < resources.size(); ++key) {
                auto& row = task.serving_resources[key][id];
                if (!row.hasCompleteDeviceValue()) {
                    continue;
                }

                const auto block = destinations[index++].block();
                auto descriptor = TransferDescriptor::deviceToHost(id, row.device_blocks, block);
                descriptor.path_index = key;
                task.transfer_task.addDescriptor(std::move(descriptor));
                row = {};
                row.host_block = block;
            }
        }
        for (size_t member = 0; member < pools.size(); ++member) {
            retainStoreBlocks(task, pools[member], std::move(device[member]));
        }
        retainStoreBlocks(task, set->hostPool(), std::move(host));
    }
    return true;
}

void StoreTaskRunner::freezeServingSeal(const Task& task) const {
    for (const auto& descriptor : task.descriptors()) {
        const auto& set = group_sets_[descriptor.group_set_id];
        set->hostPool()->freezeBlock(descriptor.singleBlockAt(Tier::HOST));
        for (size_t member = 0; member < descriptor.source_blocks.size(); ++member) {
            set->devicePools()[member]->freezeBlock(descriptor.source_blocks[member]);
        }
    }
}

void StoreTaskRunner::runTransfer(TaskPtr                        task,
                                  const BlockTransferDispatcher& transfer_dispatcher,
                                  BlockTreeCacheMetricsReporter& metrics_reporter,
                                  TransferDoneCallback           callback) {
    try {
        task->phase = Task::Phase::TRANSFERRING;
        const int64_t transfer_begin =
            metrics_reporter.reportTransferStarted(CacheTransferOperation::STORE, Tier::DEVICE, task->target_tier);

        auto stage_state = std::make_shared<TransferStageState>(
            [this, task, &metrics_reporter, transfer_begin, callback](TransferResult result) mutable {
                try {
                    static const std::vector<TransferDescriptor> empty_descriptors;
                    metrics_reporter.reportTransferFinished(CacheTransferOperation::STORE,
                                                            Tier::DEVICE,
                                                            task->target_tier,
                                                            task->descriptors().size(),
                                                            transfer_begin,
                                                            result.ok(),
                                                            result.ok() ? task->descriptors() : empty_descriptors,
                                                            group_sets_);
                    metrics_reporter.maybeReportCopyError(Tier::DEVICE, task->target_tier, result);
                } catch (const std::exception& exception) {
                    RTP_LLM_LOG_WARNING("store transfer metrics failed: %s", exception.what());
                } catch (...) {
                    RTP_LLM_LOG_WARNING("store transfer metrics failed with an unknown exception");
                }
                task->phase = Task::Phase::FINISHED;
                callback(std::move(result.status));
            });

        const auto submit_batch = [&](const std::vector<TransferDescriptor>& descriptors) {
            stage_state->addBatch();
            transfer_dispatcher.runTransfer(
                task->transfer_task.subtask(descriptors),
                [stage_state](TransferResult result) { stage_state->completeBatch(std::move(result)); });
        };
        if (task->target_tier == Tier::DISK) {
            for (const auto& descriptor : task->descriptors()) {
                submit_batch({descriptor});
            }
        } else if (!task->descriptors().empty()) {
            submit_batch(task->descriptors());
        }
        stage_state->finishSubmitting();
    } catch (const std::exception& error) {
        task->phase = Task::Phase::FINISHED;
        callback(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, error.what()));
    } catch (...) {
        task->phase = Task::Phase::FINISHED;
        callback(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "unknown store submission exception"));
    }
}

void StoreTaskRunner::releaseTaskResources(Task& task) {
    if (task.resources_released) {
        return;
    }
    while (!task.store_holds.empty()) {
        auto entry = std::move(task.store_holds.back());
        task.store_holds.pop_back();
        if (!entry.sorted_blocks.empty()) {
            entry.pool->decSortedTreeRefs(entry.sorted_blocks, BlockTreeRefType::STORE);
        }
    }
    task.resources_released = true;
}

}  // namespace rtp_llm
