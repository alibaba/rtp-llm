#pragma once

#include "group_set/GroupSet.h"
#include "BlockTreeTaskPool.h"
#include "evict/EvictionTask.h"
#include "metrics/CacheObserver.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <mutex>
#include <string_view>
#include <unordered_set>

namespace rtp_llm::c_api {

class CacheMetricsSnapshot final: public CacheObserver {
public:
    struct Batch {
        uint64_t attempts{0};
        uint64_t failures{0};
        uint64_t pages{0};
        uint64_t bytes{0};
        uint64_t microseconds{0};
    };

    enum class StoragePhase { LOOKUP, READ, PREPARE_WRITE, PUBLISH };

    using Samples = std::map<std::pair<std::string_view, std::string>, uint64_t>;

    struct Counters {
        std::array<Batch, 16> transfers{};
        std::array<Batch, 4> storage{};
        std::array<uint64_t, 8> eviction_triggers{};
        uint64_t load_joins{0};
        uint64_t load_join_wait_us{0};
        uint64_t insert_hard_stops{0};
        uint64_t unsafe_storage_replies{0};
        Samples diagnostics;
    };

    void setPageBytes(uint64_t bytes) noexcept {
        page_bytes_.store(bytes, std::memory_order_relaxed);
    }

    uint64_t pageBytes() const noexcept {
        return page_bytes_.load(std::memory_order_relaxed);
    }

    void useInternalDisk() noexcept {
        internal_disk_ = true;
    }

    void recordDiskBytes(bool write, uint64_t bytes) noexcept {
        try {
            std::lock_guard lock(mutex_);
            add("disk_io_bytes", write ? "write" : "read", bytes);
        } catch (...) {}
    }

    static int64_t nowUs() noexcept {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool enabled() const noexcept override {
        return true;
    }

    bool stageMetricsEnabled() const noexcept override {
        return true;
    }

    int64_t reportTransferStarted(TransferOperation operation, Tier source, Tier target) override {
        if (source < Tier::NONE && target < Tier::NONE) {
            std::lock_guard lock(mutex_);
            ++in_flight_[transferKey(operation, source, target)];
        }
        return nowUs();
    }

    void reportTransferFinished(TransferOperation operation,
                                Tier source,
                                Tier target,
                                size_t attempted_descriptors,
                                int64_t begin,
                                bool ok,
                                DescriptorView descriptors,
                                const std::vector<GroupSetPtr>& groups) override {
        if (source >= Tier::NONE || target >= Tier::NONE)
            return;
        uint64_t bytes = 0;
        const auto supplied_page_bytes = pageBytes();
        for (const auto& descriptor : descriptors) {
            const auto payload = groups[descriptor.group_set_id]->payloadBytes();
            bytes += supplied_page_bytes ? supplied_page_bytes : payload;
        }
        const auto elapsed = nowUs() - begin;
        const auto key = transferKey(operation, source, target);
        std::lock_guard lock(mutex_);
        auto& in_flight = in_flight_[key];
        if (in_flight)
            --in_flight;
        add("transfer_descriptors", key, attempted_descriptors);
        record(counters_.transfers[static_cast<size_t>(source) * 4 + static_cast<size_t>(target)],
               ok, descriptors.size(), bytes, elapsed);
        if (!internal_disk_ && ok && bytes && (source == Tier::DISK || target == Tier::DISK))
            add("disk_io_bytes", source == Tier::DISK ? "read" : "write", bytes);
    }

    void recordStorage(StoragePhase phase, int64_t begin, bool ok, size_t pages, bool safe = true) noexcept {
        const auto elapsed = nowUs() - begin;
        std::lock_guard lock(mutex_);
        record(counters_.storage[static_cast<size_t>(phase)], ok, pages, 0, elapsed);
        counters_.unsafe_storage_replies += !safe;
    }

    void reportDeviceWatermarkRound() noexcept {
        std::lock_guard lock(mutex_);
        ++counters_.eviction_triggers[static_cast<size_t>(Tier::DEVICE) * 2];
    }

    void reportEvictionTriggered(Tier source, CacheGroupType group, bool force) const override {
        if (source >= Tier::NONE)
            return;
        std::lock_guard lock(mutex_);
        ++counters_.eviction_triggers[static_cast<size_t>(source) * 2 + force];
        add("eviction_triggers_by_group", evictionKey(source, group, force), 1);
    }

    void reportLoadJoin(size_t dependencies) const override {
        std::lock_guard lock(mutex_);
        ++counters_.load_joins;
        add("load_join_dependencies", "", dependencies);
    }

    void reportLoadJoinWait(int64_t wait) const noexcept override {
        std::lock_guard lock(mutex_);
        counters_.load_join_wait_us += std::max<int64_t>(0, wait);
    }

    void reportInsertHardStop() const noexcept override {
        std::lock_guard lock(mutex_);
        ++counters_.insert_hard_stops;
    }

    void reportEvictionBlocks(Tier source, CacheGroupType group, bool force,
                              size_t required, size_t scheduled) const override {
        const auto key = evictionKey(source, group, force);
        std::lock_guard lock(mutex_);
        add("eviction_blocks_required", key, required);
        add("eviction_blocks_scheduled", key, scheduled);
    }

    void reportEvictionMetrics(const EvictionVictimMetrics& data) const override {
        std::lock_guard lock(mutex_);
        for (const auto trigger : {EvictionVictimTrigger::WATERMARK, EvictionVictimTrigger::FORCE_DROP}) {
            for (const auto tier : {Tier::DEVICE, Tier::HOST, Tier::DISK}) {
                for (const auto group : {CacheGroupType::FULL, CacheGroupType::LINEAR, CacheGroupType::SWA}) {
                    for (const bool drop : {false, true}) {
                        const auto& sample = data.at(trigger, tier, group, drop);
                        if (!sample.observed)
                            continue;
                        const auto key = evictionKey(tier, group, trigger == EvictionVictimTrigger::FORCE_DROP)
                                         + (drop ? "|drop" : "|evict");
                        add("eviction_victim_calls", key, sample.calls);
                        add("eviction_victim_candidates", key, sample.candidates_sum);
                        add("eviction_victim_selected", key, sample.selected);
                        add("eviction_victim_scanned", key, sample.scanned_candidates);
                        add("eviction_victim_duration_ns", key, sample.latency_sum_ns);
                        for (size_t i = 0; i < sample.skipped.size(); ++i)
                            add("eviction_victim_skipped", key + "|" + kEvictionVictimSkipReasonNames[i], sample.skipped[i]);
                    }
                }
            }
        }
    }

    void reportEvictionFinished(const EvictionTransferTask& task, const std::vector<GroupSetPtr>& groups,
                                bool success, const std::vector<bool>& skip, size_t cancelled) const override {
        if (task.descriptors().empty())
            return;
        std::lock_guard lock(mutex_);
        const auto& first = task.descriptors().front();
        add("eviction_blocks_completed",
            evictionKey(first.source_tier, groups[first.group_set_id]->groupType(), false) + "|cancelled",
            cancelled);
        for (size_t i = 0; i < task.descriptors().size(); ++i) {
            if (skip.empty() || !skip[i])
                recordEviction(task.descriptors()[i], success ? &task.timings[i] : nullptr, groups,
                               "watermark", success);
        }
    }

    void reportEvictionFinished(const EvictionDropTask& task, const std::vector<GroupSetPtr>& groups,
                                const char* trigger) const override {
        std::lock_guard lock(mutex_);
        recordEviction(task.primary_desc, &task.primary_timing, groups, trigger, true);
        for (size_t i = 0; i < task.dependent_prune_descs.size(); ++i)
            recordEviction(task.dependent_prune_descs[i], &task.dependent_prune_timings[i], groups, trigger, true);
        for (size_t i = 0; i < task.cascade_descs.size(); ++i)
            recordEviction(task.cascade_descs[i], &task.cascade_timings[i], groups, trigger, true);
    }

    void reportEvictionDescriptor(const TransferDescriptor& descriptor, const EvictionTimingMetrics& timing,
                                  const std::vector<GroupSetPtr>& groups, const char* trigger,
                                  bool success) const override {
        std::lock_guard lock(mutex_);
        recordEviction(descriptor, success ? &timing : nullptr, groups, trigger, success);
    }

    void reportCacheReuseTimeMetrics(const std::vector<BlockTreeCacheReuseTimeMetrics>& samples) const override {
        if (samples.empty())
            return;
        std::lock_guard lock(mutex_);
        for (const auto& sample : samples) {
            const auto key = std::string(tierName(sample.tier)) + "|" + metricCacheGroupTypeName(sample.group_type);
            add("reuse_samples", key + "|hit", 1);
            add("reuse_idle_ms", key + "|hit", std::max<int64_t>(0, sample.reuse_block_hit_idletime_ms));
            if (sample.reuse_block_first_hit_idletime_ms) {
                add("reuse_samples", key + "|first_hit", 1);
                add("reuse_idle_ms", key + "|first_hit", std::max<int64_t>(0, *sample.reuse_block_first_hit_idletime_ms));
            }
        }
    }

    void reportUnfreezeMetrics(const std::vector<TransferTargetBlock>& blocks,
                               const std::string& backend, bool forced) const override {
        std::map<const IBlockPool*, std::unordered_set<BlockIdxType>> released;
        for (const auto& block : blocks)
            released[block.pool.get()].insert(block.block);
        std::lock_guard lock(mutex_);
        for (const auto& [pool, ids] : released)
            add("unfrozen_blocks", std::string(poolType(*pool)) + "|" + pool->poolName() + "|" + backend
                                   + (forced ? "|true" : "|false"), ids.size());
    }

    void reportInvariantViolation(size_t group, const char* type, const char* reason, bool stable) const noexcept override {
        try {
            const auto key = std::to_string(group) + "|" + type + "|" + reason + (stable ? "|stable" : "|transient");
            std::lock_guard lock(mutex_);
            add("invariant_violations", key, 1);
        } catch (...) {}
    }

    void maybeReportCopyError(Tier source, Tier target, const TransferResult& result) const override {
        if (result.ok())
            return;
        const auto key = std::string(tierName(source)) + "|" + tierName(target) + "|" + cacheCopyErrorName(result.copy_error);
        std::lock_guard lock(mutex_);
        add("copy_errors", key, 1);
    }

    void reportDiskLoadStage(const char* stage, int64_t latency, bool ok, int64_t rank,
                             const char* scope) const noexcept override {
        reportTransferStage(stage, latency, ok, rank, scope, "load", "DISK", "DEVICE");
    }

    void reportTransferStage(const char* stage, int64_t latency, bool ok, int64_t rank, const char* scope,
                             const char* operation, const char* source, const char* target) const noexcept override {
        if (latency < 0)
            return;
        try {
            const auto key = std::string(stage) + "|" + scope + "|" + operation + "|" + source + "|" + target
                             + "|" + std::to_string(rank) + (ok ? "|success" : "|failure");
            std::lock_guard lock(mutex_);
            add("transfer_stage_calls", key, 1);
            add("transfer_stage_duration", key, latency);
        } catch (...) {}
    }

    void reportQueueBacklog(const BlockTreeQueueSizes& queues, const char* pool) const override {
        std::lock_guard lock(mutex_);
        queue_depth_[std::string(pool) + "|load"] = queues.load;
        queue_depth_[std::string(pool) + "|background"] = queues.background;
        queue_depth_[std::string(pool) + "|completion"] = queues.completion;
    }

    Samples gauges() const {
        std::lock_guard lock(mutex_);
        Samples result;
        for (const auto& [key, count] : in_flight_)
            result[{"transfer_in_flight", key}] = count;
        for (const auto& [key, count] : queue_depth_)
            result[{"task_queue_depth", key}] = count;
        return result;
    }

    static const char* poolType(const IBlockPool& pool) {
        switch (pool.poolType()) {
            case BlockPoolType::DEVICE: return "DEVICE";
            case BlockPoolType::HOST: return "HOST";
            case BlockPoolType::DISK: return "DISK";
        }
        return "UNKNOWN";
    }

    Counters take() {
        std::lock_guard lock(mutex_);
        Counters result = counters_;
        counters_ = {};
        return result;
    }

private:
    void add(const char* metric, const std::string& key, uint64_t value) const {
        counters_.diagnostics[{metric, key}] += value;
    }

    static std::string transferKey(TransferOperation operation, Tier source, Tier target) {
        return std::string(transferOperationName(operation)) + "|" + tierName(source) + "|" + tierName(target);
    }

    static std::string evictionKey(Tier source, CacheGroupType group, bool force) {
        return std::string(tierName(source)) + "|" + metricCacheGroupTypeName(group)
               + (force ? "|force_drop" : "|watermark");
    }

    void recordEviction(const TransferDescriptor& descriptor, const EvictionTimingMetrics* timing,
                        const std::vector<GroupSetPtr>& groups, const char* trigger, bool success) const {
        const auto key = std::string(tierName(descriptor.source_tier)) + "|"
                         + metricCacheGroupTypeName(groups[descriptor.group_set_id]->groupType()) + "|" + trigger;
        add("eviction_blocks_completed", key + (success ? "|success" : "|failure"), 1);
        if (timing) {
            add("eviction_block_lifetime_us", key,
                std::max<int64_t>(0, timing->selected_time_us - timing->tier_enter_time_us));
            add("eviction_block_idle_us", key,
                std::max<int64_t>(0, timing->selected_time_us - timing->last_access_time_us));
        }
    }

    static void record(Batch& sample, bool ok, size_t pages, uint64_t bytes, int64_t microseconds) noexcept {
        ++sample.attempts;
        sample.failures += !ok;
        if (ok) {
            sample.pages += pages;
            sample.bytes += bytes;
        }
        sample.microseconds += std::max<int64_t>(0, microseconds);
    }

    std::atomic<uint64_t> page_bytes_{0};
    bool internal_disk_{false};
    mutable std::mutex mutex_;
    mutable Counters counters_;
    std::map<std::string, uint64_t> in_flight_;
    mutable std::map<std::string, uint64_t> queue_depth_;
};

}
