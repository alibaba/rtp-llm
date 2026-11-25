#include "rtp_llm/cpp/cache/connector/p2p/P2PWriteWorkerUtil.h"

#include "rtp_llm/cpp/cache/connector/p2p/LayerCacheBufferUtil.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PKeyUtil.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include <algorithm>
#include <exception>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <set>

namespace rtp_llm {

void WritebackStepTracker::advanceCompleted(uint64_t through_step) {
    while (!pending_.empty() && pending_.front().first <= through_step && pending_.front().second->query()) {
        completed_step_ = pending_.front().first;
        pending_.pop_front();
    }
}

void WritebackStepTracker::publish(uint64_t step, const std::shared_ptr<c10::Event>& event) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!event) {
        // The executor has already synchronized the local device.
        completed_step_ = step;
        pending_.clear();
        return;
    }
    advanceCompleted(step);
    pending_.emplace_back(step, event);
}

ErrorInfo WritebackStepTracker::wait(uint64_t step, p2p_internal::WriteTaskGroup& group) {
    if (step == 0) {
        return ErrorInfo(ErrorCode::INVALID_PARAMS, "writeback requires a Decode KV step");
    }
    std::unique_lock<std::mutex> lock(group.mutex);
    while (!group.cancelled && P2PNotification::nowMs() < group.stop_at_ms) {
        {
            std::lock_guard<std::mutex> progress_lock(mutex_);
            // A ready step must not poll or wait on any newer event.
            if (completed_step_ < step) {
                advanceCompleted(step);
            }
            if (completed_step_ >= step) {
                return ErrorInfo::OkStatus();
            }
        }
        group.cv.wait_for(lock, std::chrono::milliseconds(1));
    }
    return group.cancelled ? ErrorInfo(ErrorCode::CANCELLED, "writeback cancelled while waiting for Decode KV") :
                             ErrorInfo(ErrorCode::GENERATE_TIMEOUT, "writeback timed out waiting for Decode KV");
}

}  // namespace rtp_llm

namespace rtp_llm::p2p_internal {

void WriteTaskGroup::cancel() {
    std::vector<transfer::IKVCacheRecvTaskPtr> pending;
    {
        std::lock_guard<std::mutex> lock(mutex);
        cancelled = true;
        if (lease->isStopped()) {
            return;
        }
        lease->seal();
        for (const auto& [key, task] : tasks) {
            pending.push_back(task);
        }
        cv.notify_all();
    }
    for (const auto& task : pending) {
        task->cancel();
    }
}

void WriteTaskGroup::watchTask(const std::string& key, const transfer::IKVCacheRecvTaskPtr& task) {
    task->setDoneCallback(
        [weak = weak_from_this(), weak_task = std::weak_ptr<transfer::IKVCacheRecvTask>(task), key]() {
            if (auto group = weak.lock()) {
                std::lock_guard<std::mutex> lock(group->mutex);
                if (auto completed = weak_task.lock(); completed && !completed->success() && group->error.ok()) {
                    group->error = ErrorInfo(transfer::toErrorCode(completed->errorCode()),
                                             "write transfer key=" + key + ": " + completed->errorMessage());
                }
                group->lease->onTransferFinished();
                group->cv.notify_all();
            }
        });
}

void WriteTaskGroup::queryLeaseStatus(bool& sealed, int& started_ops, int& finished_ops, bool& stopped) {
    std::lock_guard<std::mutex> lock(mutex);
    sealed       = lease->isSealed();
    started_ops  = lease->startedOps();
    finished_ops = lease->finishedOps();
    stopped      = lease->isStopped();
}

ErrorInfo WriteTaskGroup::waitDone() {
    std::unique_lock<std::mutex> lock(mutex);
    const auto deadline = std::chrono::steady_clock::time_point(std::chrono::milliseconds(stop_at_ms));
    if (!cv.wait_until(lock, deadline, [this]() { return lease->isStopped() || cancelled || error.hasError(); })
        && error.ok()) {
        error = ErrorInfo(ErrorCode::GENERATE_TIMEOUT, "write transfer deadline exceeded");
    }
    if (error.ok() && cancelled) {
        error = ErrorInfo(ErrorCode::CANCELLED, "write transfer cancelled");
    }
    const auto result = error;
    lock.unlock();
    if (result.hasError()) {
        cancel();
    }
    return result;
}

void WriteTaskGroup::releaseStoppedTasks() {
    std::lock_guard<std::mutex> lock(mutex);
    if (lease->isStopped()) {
        tasks.clear();
    }
}

KVCacheResourcePtr WriteTaskGroup::sourceResource() {
    std::lock_guard<std::mutex> lock(mutex);
    return source_resource_;
}

bool WriteTaskGroup::beginSourceTransfer(int64_t deadline) {
    std::lock_guard<std::mutex> lock(mutex);
    if (source_submitted_ || cancelled || !source_resource_) {
        return false;
    }
    stop_at_ms        = std::min(stop_at_ms, writebackSteadyDeadline(deadline));
    source_submitted_ = true;
    return true;
}

void WriteTaskGroup::releaseSourceResource() {
    std::lock_guard<std::mutex> lock(mutex);
    source_resource_.reset();
}

ErrorInfo buildWriteUnits(const std::string&                          unique_key,
                          int64_t                                     deadline_ms,
                          const P2PWorkerRoutePlan&                   worker_plan,
                          const P2PConnectorWorkerConfig&             config,
                          const std::shared_ptr<LayerBlockConverter>& converter,
                          bool                                        sending,
                          std::vector<WriteTransferUnit>&             units) {
    units.clear();
    const auto reject = [](const std::string& message) {
        return ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED, message);
    };
    if (!config.cache_config || !converter || unique_key.empty() || deadline_ms <= currentTimeMs()) {
        return reject("write request has no topology, key, converter, or live deadline");
    }
    std::set<int>                  route_ids;
    std::set<std::string>          unit_keys;
    std::map<uintptr_t, uintptr_t> recv_ranges;
    for (const auto& route : worker_plan.routes) {
        if (route.route_id < 0 || !route_ids.insert(route.route_id).second || route.layer_buffers.empty()) {
            return reject("write route has invalid/duplicate id or no layer blocks");
        }
        if (sending && (route.dst_ip.empty() || route.dst_port == 0 || route.dst_port > 65535)) {
            return reject("write route has invalid peer endpoint");
        }
        for (const auto& buffer : route.layer_buffers) {
            if (!buffer || buffer->getLayerId() < 0
                || buffer->cacheTag() != route.cache_tag || buffer->blockIdMap().empty()) {
                return reject("write route has invalid layer, tag, or key/block pairs");
            }
            const auto& config_cache = *config.cache_config;
            if (!config_cache.hasGroup(buffer->cacheTag())) {
                return reject("write tag does not belong to layer");
            }
            const auto global =
                p2pWireLayerId(config_cache, config_cache.moduleOfTag(buffer->cacheTag()), buffer->getLayerId());
            if (!global || !p2pModuleLayerId(&config_cache, buffer->cacheTag(), *global, P2PLayerIdSpace::Wire)) {
                return reject("write tag does not belong to layer");
            }
            const auto key = P2PKeyUtil::makeWriteBackRouteLayerKey(unique_key,
                                                                    *global,
                                                                    buffer->cacheTag(),
                                                                    route.route_id,
                                                                    worker_plan.plan_digest);
            if (!unit_keys.insert(key).second) {
                return reject("duplicate write layer/tag within route");
            }
            for (const auto& [cache_key, block_id] : buffer->blockIdMap()) {
                if (block_id <= 0) {
                    return reject("write request contains invalid block");
                }
            }
            WriteTransferUnit unit;
            unit.key = key;
            try {
                const auto& spec = config.cache_config->group(buffer->cacheTag()).spec;
                if (spec && spec->type == KVCacheSpecType::LinearAttention && route.partition.count != 1) {
                    return reject("LINEAR asymmetric TP requires a state-aware partition layout");
                }
                auto key_block_infos = LayerCacheBufferUtil::buildKeyBlockInfosSliced(
                    converter,
                    buffer,
                    route.partition.count,
                    route.partition.id,
                    route.slice,
                    route.slice_payload_bytes ? route.slice_payload_bytes : (spec ? spec->k_block_payload_bytes() : 0));
                if (!key_block_infos.ok()) {
                    return key_block_infos.status();
                }
                unit.blocks = std::move(key_block_infos.value());
            } catch (const std::exception& e) {
                return reject(std::string("write block conversion failed: ") + e.what());
            }
            for (const auto& [cache_key, info] : unit.blocks) {
                if (!info || info->blocks.empty()) {
                    return reject("write block has no memory ranges");
                }
                for (const auto& block : info->blocks) {
                    if (!block.addr || block.size_bytes == 0) {
                        return reject("write block has an invalid memory range");
                    }
                    if (!sending) {
                        const auto begin = reinterpret_cast<uintptr_t>(block.addr);
                        if (block.size_bytes > std::numeric_limits<uintptr_t>::max() - begin) {
                            return reject("write block memory range overflows");
                        }
                        const auto end  = begin + block.size_bytes;
                        const auto next = recv_ranges.lower_bound(begin);
                        if ((next != recv_ranges.end() && next->first < end)
                            || (next != recv_ranges.begin() && std::prev(next)->second > begin)) {
                            return reject("write routes overlap destination byte ranges");
                        }
                        recv_ranges.emplace(begin, end);
                    }
                }
            }
            if (unit.blocks.size() != buffer->blockIdMap().size()) {
                return reject("write block conversion omitted keys");
            }
            if (sending) {
                unit.ip   = route.dst_ip;
                unit.port = route.dst_port;
            }
            units.push_back(std::move(unit));
        }
    }
    return ErrorInfo::OkStatus();
}

}  // namespace rtp_llm::p2p_internal
