#pragma once

#include "group_set/GroupSet.h"
#include "metrics/CacheObserver.h"

#include <algorithm>
#include <array>
#include <mutex>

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

    struct Counters {
        std::array<Batch, 16> transfers{};
        std::array<Batch, 4> storage{};
        std::array<uint64_t, 8> eviction_triggers{};
        uint64_t load_joins{0};
        uint64_t load_join_wait_us{0};
        uint64_t insert_hard_stops{0};
        uint64_t unsafe_storage_replies{0};
    };

    static int64_t nowUs() noexcept {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    int64_t reportTransferStarted(TransferOperation, Tier, Tier) noexcept override {
        return nowUs();
    }

    void reportTransferFinished(TransferOperation,
                                Tier source,
                                Tier target,
                                size_t,
                                int64_t begin,
                                bool ok,
                                DescriptorView descriptors,
                                const std::vector<GroupSetPtr>& groups) noexcept override {
        if (source >= Tier::NONE || target >= Tier::NONE)
            return;
        uint64_t bytes = 0;
        for (const auto& descriptor : descriptors)
            bytes += groups[descriptor.group_set_id]->payloadBytes();
        const auto elapsed = nowUs() - begin;
        std::lock_guard lock(mutex_);
        record(counters_.transfers[static_cast<size_t>(source) * 4 + static_cast<size_t>(target)],
               ok, descriptors.size(), bytes, elapsed);
    }

    void recordStorage(StoragePhase phase, int64_t begin, bool ok, size_t pages, bool safe = true) noexcept {
        const auto elapsed = nowUs() - begin;
        std::lock_guard lock(mutex_);
        record(counters_.storage[static_cast<size_t>(phase)], ok, pages, 0, elapsed);
        counters_.unsafe_storage_replies += !safe;
    }

    void reportEvictionTriggered(Tier source, CacheGroupType, bool force) const noexcept override {
        if (source >= Tier::NONE)
            return;
        std::lock_guard lock(mutex_);
        ++counters_.eviction_triggers[static_cast<size_t>(source) * 2 + force];
    }

    void reportLoadJoin(size_t) const noexcept override {
        std::lock_guard lock(mutex_);
        ++counters_.load_joins;
    }

    void reportLoadJoinWait(int64_t wait) const noexcept override {
        std::lock_guard lock(mutex_);
        counters_.load_join_wait_us += std::max<int64_t>(0, wait);
    }

    void reportInsertHardStop() const noexcept override {
        std::lock_guard lock(mutex_);
        ++counters_.insert_hard_stops;
    }

    Counters take() {
        std::lock_guard lock(mutex_);
        Counters result = counters_;
        counters_ = {};
        return result;
    }

private:
    static void record(Batch& sample, bool ok, size_t pages, uint64_t bytes, int64_t microseconds) noexcept {
        ++sample.attempts;
        sample.failures += !ok;
        if (ok) {
            sample.pages += pages;
            sample.bytes += bytes;
        }
        sample.microseconds += std::max<int64_t>(0, microseconds);
    }

    mutable std::mutex mutex_;
    mutable Counters counters_;
};

}
