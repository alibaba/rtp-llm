#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace navi_sched {

// Optional diagnostics: eligible rounds sample once in ten; the graph caps the
// number of actual captures rather than spending the limit on smaller rounds.
inline bool shouldTraceSchedulePerformance(uint64_t scheduleId) {
    static const bool enabled = [] {
        const auto *value = std::getenv("NAVI_SCHED_PERFORMANCE_TRACE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled && scheduleId % 10 == 0;
}

class SchedulePerformanceSampleBudget {
public:
    explicit SchedulePerformanceSampleBudget(size_t limit): _limit(limit) {}
    bool tryAcquire() {
        auto samples = _samples.load(std::memory_order_relaxed);
        while (samples < _limit) {
            if (_samples.compare_exchange_weak(samples, samples + 1, std::memory_order_relaxed))
                return true;
        }
        return false;
    }

private:
    const size_t        _limit;
    std::atomic<size_t> _samples{0};
};

struct ScheduleCacheMatchTiming {
    int64_t calls = 0;
    int64_t physicalLockWaitUs = 0;
    int64_t pendingLockWaitUs = 0;
    int64_t matchUs = 0;
    int64_t maxPhysicalLockWaitUs = 0;
    int64_t maxPendingLockWaitUs = 0;

    static ScheduleCacheMatchTiming *&current() {
        static thread_local ScheduleCacheMatchTiming *timing = nullptr;
        return timing;
    }
};

// The matcher runs synchronously on the preparation worker. No cross-thread
// state, communication, or locking is needed to associate its timings.
class ScheduleCacheMatchTimingScope {
public:
    explicit ScheduleCacheMatchTimingScope(ScheduleCacheMatchTiming *timing)
        : _previous(ScheduleCacheMatchTiming::current()) {
        ScheduleCacheMatchTiming::current() = timing;
    }
    ~ScheduleCacheMatchTimingScope() {
        ScheduleCacheMatchTiming::current() = _previous;
    }
    ScheduleCacheMatchTimingScope(const ScheduleCacheMatchTimingScope &) = delete;
    ScheduleCacheMatchTimingScope &operator=(const ScheduleCacheMatchTimingScope &) = delete;
private:
    ScheduleCacheMatchTiming *_previous;
};

} // namespace navi_sched
