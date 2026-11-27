#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeReclaimer.h"

#include <algorithm>
#include <climits>
#include <exception>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>

#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/IBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/CacheObserver.h"
#include "rtp_llm/cpp/cache/block_tree_cache/diagnostic/CacheDiagnostics.h"

namespace rtp_llm {
BlockTreeReclaimer::BlockTreeReclaimer(std::shared_ptr<CacheObserver> metrics):
    metrics_(std::move(metrics)) {}

BlockTreeReclaimer::~BlockTreeReclaimer() {
    stop();
}

void BlockTreeReclaimer::configureLocal(int64_t interval, int64_t timeout, int64_t force_timeout) {
    remote_workers_.reset();
    rank_ = 0;
    interval_ms_ = interval;
    timeout_ms_ = timeout;
    force_release_timeout_ms_ = force_timeout;
}

bool BlockTreeReclaimer::start() {
    if (interval_ms_ < 0 || interval_ms_ > INT_MAX || timeout_ms_ <= 0 || timeout_ms_ > INT_MAX
        || force_release_timeout_ms_ < 0 || force_release_timeout_ms_ > INT_MAX)
        return false;
    if (!threads_.empty())
        return true;
    stopped_ = false;
    try {
        auto start_worker = [this](auto method, int64_t interval) {
            threads_.emplace_back(&BlockTreeReclaimer::periodic, this, method, interval);
        };
        start_worker(&BlockTreeReclaimer::cleanupExpiredMissing, 60000);
        if (rank_ == 0) {
            start_worker(&BlockTreeReclaimer::drainForget, 100);
            if (interval_ms_ > 0)
                start_worker(&BlockTreeReclaimer::queryFrozen, interval_ms_);
            if (interval_ms_ > 0 && force_release_timeout_ms_ > 0)
                start_worker(&BlockTreeReclaimer::releaseExpired, std::min(interval_ms_, force_release_timeout_ms_));
        }
    } catch (...) {
        stop();
        return false;
    }
    return true;
}

void BlockTreeReclaimer::stop() noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
    }
    cv_.notify_all();
    for (auto& worker : threads_)
        worker.join();
    threads_.clear();
}

void BlockTreeReclaimer::periodic(void (BlockTreeReclaimer::*work)(), int64_t interval) {
    while (!stopped_) {
        try {
            (this->*work)();
        } catch (const std::exception& error) {
            BTC_LOG_WARNING("block tree reclamation failed: %s", error.what());
        } catch (...) {
            BTC_LOG_WARNING("block tree reclamation failed");
        }
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait_for(lock, std::chrono::milliseconds(interval), [this] { return stopped_.load(); });
    }
}

bool BlockTreeReclaimer::registerTask(TransferCompletionKey trace, Participants participants,
                                      std::vector<TransferTargetBlock> targets, std::string backend,
                                      std::function<void()> on_frozen_workers_safe, TargetCustody custody) {
    if (static_cast<bool>(custody.freeze) != static_cast<bool>(custody.release))
        return false;
    if (trace.trace_id.empty() || participants.ranks == 0 || (!participants.remote && participants.ranks != 1))
        return false;
    Task task;
    task.forget.push_back({std::move(trace), participants});
    task.targets = std::move(targets);
    task.backend = std::move(backend);
    task.custody = std::move(custody);
    task.on_frozen_workers_safe = std::move(on_frozen_workers_safe);
    const auto& id = task.forget.front().trace.trace_id;
    std::lock_guard<std::mutex> lock(mutex_);
    return !frozen_.count(id) && registered_.try_emplace(id, std::move(task)).second;
}

void BlockTreeReclaimer::unregisterTask(const TransferCompletionKey& trace) {
    TaskMap::node_type task;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        task = registered_.extract(trace.trace_id);
    }
    if (task)
        unregisterTask(std::move(task), false);
}

void BlockTreeReclaimer::freezeTargetBlocksWithTraceIDAndStillIOWorkerID(const TransferCompletionKey& trace,
                                                                         const std::vector<size_t>& workers) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = registered_.find(trace.trace_id);
    if (it == registered_.end())
        return;
    auto& task = it->second;
    const auto ranks = task.forget.front().participants.ranks;
    auto& pending = task.pending;
    pending = workers;
    if (pending.empty()) {
        pending.resize(ranks);
        std::iota(pending.begin(), pending.end(), size_t{0});
    } else {
        std::sort(pending.begin(), pending.end());
        pending.erase(std::unique(pending.begin(), pending.end()), pending.end());
        BTC_CHECK(pending.back() < ranks);
    }
    if (task.custody.freeze) {
        task.custody.freeze();
        task.frozen_at = Clock::now();
        frozen_.insert(registered_.extract(it));
        return;
    }
    std::map<IBlockPool*, std::set<BlockIdxType>> groups;
    for (const auto& target : task.targets) {
        BTC_CHECK(target.pool != nullptr);
        groups[target.pool.get()].insert(target.block);
    }
    std::vector<std::function<void()>> release;
    for (const auto& [pool, blocks] : groups)
        release.push_back(pool->prepareFrozenReferenceRelease({blocks.begin(), blocks.end()}));
    task.release = std::move(release);
    task.frozen_at = Clock::now();
    for (const auto& [pool, blocks] : groups)
        for (const auto block : blocks)
            pool->freezeBlock(block);
    frozen_.insert(registered_.extract(it));
}

bool BlockTreeReclaimer::markWorkerSafe(const TransferCompletionKey& trace, size_t worker) {
    TaskMap::node_type task;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = frozen_.find(trace.trace_id);
        if (it == frozen_.end())
            return false;
        auto& pending = it->second.pending;
        const auto pos = std::lower_bound(pending.begin(), pending.end(), worker);
        if (pos == pending.end() || *pos != worker)
            return false;
        pending.erase(pos);
        if (!pending.empty())
            return false;
        task = frozen_.extract(it);
    }
    unregisterTask(std::move(task), false);
    return true;
}

bool BlockTreeReclaimer::forceRelease(const TransferCompletionKey& trace) {
    TaskMap::node_type task;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = frozen_.find(trace.trace_id);
        if (it == frozen_.end() || it->second.on_frozen_workers_safe)
            return false;
        task = frozen_.extract(it);
    }
    if (!task)
        return false;
    unregisterTask(std::move(task), true);
    return true;
}

void BlockTreeReclaimer::unregisterTask(TaskMap::node_type task, bool forced) {
    auto& entry = task.mapped();
    if (entry.custody.release && entry.frozen_at != Clock::time_point{})
        entry.custody.release();
    for (auto& release_blocks : entry.release)
        release_blocks();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entry.forget.front().forced = forced;
        forget_queue_.splice(forget_queue_.end(), entry.forget);
    }
    if (entry.on_frozen_workers_safe && entry.frozen_at != Clock::time_point{} && !forced) {
        entry.on_frozen_workers_safe();
    }
    if (metrics_ && entry.frozen_at != Clock::time_point{}) {
        try {
            metrics_->reportUnfreezeMetrics(entry.targets, entry.backend, forced);
        } catch (...) {
            BTC_LOG_WARNING("failed to report unfreeze metrics for trace=%s", task.key().c_str());
        }
    }
}

void BlockTreeReclaimer::releaseExpired() {
    if (force_release_timeout_ms_ == 0)
        return;
    std::vector<TransferCompletionKey> expired;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto cutoff = Clock::now() - std::chrono::milliseconds(force_release_timeout_ms_);
        for (const auto& [id, task] : frozen_)
            if (!task.on_frozen_workers_safe && task.frozen_at <= cutoff)
                expired.push_back(task.forget.front().trace);
    }
    for (const auto& trace : expired) {
        if (stopped_)
            break;
        if (forceRelease(trace))
            BTC_LOG_WARNING("forced release of frozen transfer trace=%s", trace.trace_id.c_str());
    }
}

void BlockTreeReclaimer::queryFrozen() {
    std::vector<TransferCompletionKey> local;
    std::map<std::vector<size_t>, std::vector<TransferCompletionKey>> remote;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& [id, task] : frozen_) {
            const auto& route = task.forget.front();
            if (!route.participants.remote)
                local.push_back(route.trace);
            else if (remote_workers_ && remote_workers_->rankCount() == route.participants.ranks)
                remote[task.pending].push_back(route.trace);
        }
    }
    for (const auto& trace : local) {
        if (stopped_)
            return;
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms_);
        try {
            const auto state = queryOne(trace.trace_id, deadline);
            if (!stopped_ && Clock::now() <= deadline && (state == State::BUFFER_SAFE || state == State::REJECTED))
                markWorkerSafe(trace, 0);
        } catch (...) {
            continue;
        }
    }
    for (const auto& [workers, traces] : remote) {
        for (size_t begin = 0; begin < traces.size(); begin += kQueryBatchSize) {
            if (stopped_)
                return;
            try {
                remote_workers_->query(workers, traces.data() + begin, std::min(kQueryBatchSize, traces.size() - begin),
                                       Clock::now() + std::chrono::milliseconds(timeout_ms_));
            } catch (...) {
                continue;
            }
        }
    }
}

std::vector<bool> BlockTreeReclaimer::forget(const std::vector<TransferCompletionKey>& traces, Participants participants, bool forced) {
    const auto deadline = Clock::now() + std::chrono::seconds(1);
    const auto ranks = participants.ranks;
    std::vector<bool> done(traces.size(), false);
    if (!participants.remote) {
        for (size_t i = 0; i < traces.size() && Clock::now() < deadline && !stopped_; ++i)
            done[i] = forgetOne(traces[i].trace_id, forced) == ForgetResult::DONE;
        return done;
    }
    if (!remote_workers_ || remote_workers_->rankCount() != ranks)
        return done;
    return remote_workers_->forget(traces, forced, deadline);
}

void BlockTreeReclaimer::drainForget() {
    std::list<Route> work;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        work.swap(forget_queue_);
    }
    while (!work.empty() && !stopped_) {
        const auto& route = work.front();
        auto end = work.begin();
        std::vector<TransferCompletionKey> traces;
        try {
            while (end != work.end() && end->forced == route.forced && end->participants.remote == route.participants.remote
                   && end->participants.ranks == route.participants.ranks && traces.size() < kForgetBatchSize) {
                traces.push_back(end->trace);
                ++end;
            }
            const auto done = forget(traces, route.participants, route.forced);
            auto it = work.begin();
            for (bool acknowledged : done) {
                auto current = it++;
                if (acknowledged)
                    work.erase(current);
            }
        } catch (...) {
            if (end == work.begin())
                break;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        forget_queue_.splice(forget_queue_.end(), work, work.begin(), end);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    forget_queue_.splice(forget_queue_.end(), work);
}

bool BlockTreeReclaimer::registerOnWorkerTaskWithTraceID(const std::string& id, QueryCallback offeredQuery, ForgetCallback offeredForget) {
    if (id.empty())
        return false;
    std::lock_guard<std::mutex> lock(worker_mutex_);
    const auto [it, inserted] = records_.try_emplace(id);
    if (inserted) {
        it->second.query = std::move(offeredQuery);
        it->second.forget = std::move(offeredForget);
    } else if (it->second.state == State::REJECTED) {
        expirations_.erase(it->second.expiry);
        records_.erase(it);
    }
    return inserted;
}

bool BlockTreeReclaimer::ioFinishedOnWorkerWithTraceID(const std::string& id) {
    std::lock_guard<std::mutex> lock(worker_mutex_);
    const auto it = records_.find(id);
    if (it == records_.end())
        return false;
    if (it->second.state == State::REJECTED)
        extendMissing(it->second);
    else
        it->second.state = State::BUFFER_SAFE;
    return true;
}

std::vector<BlockTreeReclaimer::State> BlockTreeReclaimer::queryIfIoFinishedInOneWorkerWithTraceIDs(const std::vector<std::string>& ids) {
    std::vector<State> result;
    result.reserve(ids.size());
    for (const auto& id : ids)
        result.push_back(queryOne(id));
    return result;
}

std::vector<BlockTreeReclaimer::ForgetResult> BlockTreeReclaimer::forgetTaskInfoOnWorker(const std::vector<std::string>& ids, bool forced) {
    std::vector<ForgetResult> result;
    result.reserve(ids.size());
    for (const auto& id : ids)
        result.push_back(forgetOne(id, forced));
    return result;
}

void BlockTreeReclaimer::setRecoveryMaintenance(std::function<void()> maintenance) {
    std::lock_guard<std::mutex> lock(mutex_);
    recovery_maintenance_ = std::move(maintenance);
}

void BlockTreeReclaimer::cleanupExpiredMissing() {
    std::function<void()> maintenance;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        maintenance = recovery_maintenance_;
    }
    if (maintenance)
        maintenance();
    std::unique_lock<std::mutex> lock(worker_mutex_, std::try_to_lock);
    if (!lock.owns_lock())
        return;
    const auto now = now_();
    size_t removed = 0;
    while (removed < 128 && !expirations_.empty() && expirations_.begin()->first <= now) {
        records_.erase(expirations_.begin()->second);
        expirations_.erase(expirations_.begin());
        ++removed;
    }
}

BlockTreeReclaimer::State BlockTreeReclaimer::localState(const std::string& id) const {
    std::lock_guard<std::mutex> lock(worker_mutex_);
    const auto it = records_.find(id);
    return it == records_.end() ? State::UNKNOWN : it->second.state;
}

void BlockTreeReclaimer::extendMissing(Record& record) {
    const auto hour = std::chrono::hours(1);
    const auto base = std::max(now_(), record.expiry->first);
    auto node = expirations_.extract(record.expiry);
    node.key() = std::min(base, Clock::time_point::max() - hour) + hour;
    record.expiry = expirations_.insert(std::move(node));
}

BlockTreeReclaimer::Record& BlockTreeReclaimer::findOrRejectMissing(const std::string& id) {
    const auto [it, inserted] = records_.try_emplace(id);
    auto& record = it->second;
    if (inserted) {
        try {
            record.expiry = expirations_.emplace(Clock::time_point::min(), id);
        } catch (...) {
            records_.erase(it);
            throw;
        }
        record.state = State::REJECTED;
    }
    return record;
}

BlockTreeReclaimer::State BlockTreeReclaimer::queryOne(const std::string& id, Clock::time_point deadline) {
    if (id.empty())
        return State::UNKNOWN;
    std::unique_lock<std::mutex> lock(worker_mutex_);
    auto& record = findOrRejectMissing(id);
    if (record.state == State::REJECTED) {
        extendMissing(record);
    } else if (record.state == State::RUNNING && record.query && !record.forgetting) {
        ++record.queries;
        lock.unlock();
        try {
            if (record.query(deadline))
                ioFinishedOnWorkerWithTraceID(id);
        } catch (const std::exception& error) {
            BTC_LOG_WARNING("worker buffer safety query failed: trace=%s, reason=%s", id.c_str(), error.what());
        } catch (...) {
            BTC_LOG_WARNING("worker buffer safety query failed: trace=%s, reason=unknown exception", id.c_str());
        }
        lock.lock();
        --record.queries;
    }
    return record.state;
}

BlockTreeReclaimer::ForgetResult BlockTreeReclaimer::forgetOne(const std::string& id, bool forced) {
    if (id.empty())
        return ForgetResult::INVALID;
    std::unique_lock<std::mutex> lock(worker_mutex_);
    const bool missing = records_.find(id) == records_.end();
    auto& record = findOrRejectMissing(id);
    if (record.state == State::REJECTED) {
        if (missing)
            extendMissing(record);
        return ForgetResult::DONE;
    }
    if ((!forced && record.state != State::BUFFER_SAFE) || record.queries || record.forgetting)
        return ForgetResult::RUNNING;
    if (record.forget) {
        record.forgetting = true;
        lock.unlock();
        try {
            record.forget(forced);
        } catch (...) {
            lock.lock();
            record.forgetting = false;
            return ForgetResult::FAILED;
        }
        lock.lock();
    }
    auto removed = records_.extract(id);
    lock.unlock();
    return ForgetResult::DONE;
}

}  // namespace rtp_llm
