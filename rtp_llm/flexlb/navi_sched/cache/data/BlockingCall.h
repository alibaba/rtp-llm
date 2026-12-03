#pragma once
#include <set>
#include <vector>
#include "autil/Lock.h"
#include "autil/TimeUtility.h"
#include "data/CallData.h"

namespace navi_sched {
namespace cache {
struct CallResults {
    std::vector<std::shared_ptr<OperationData>> replies;
    std::vector<CallFailure> failures;
};
// Application caller owns waiting; Navi dispatch only invokes the closure.
class BlockingCall : public DetailedCallClosure {
public:
    explicit BlockingCall(size_t count) : _replies(count), _failures(count), _remaining(count) {}
    void runWithFailure(size_t index, const std::shared_ptr<OperationData> &reply,
                        const CallFailure &failure) override {
        autil::ScopedLock lock(_condition);
        if (_retired || index >= _replies.size() || _delivered.count(index)) { return; }
        _delivered.insert(index);
        _replies[index] = reply;
        _failures[index] = reply ? CallFailure{} : failure;
        if (!reply && _failures[index].reason == CallFailureReason::NONE) {
            _failures[index].reason = CallFailureReason::UNKNOWN;
        }
        --_remaining;
        _condition.broadcast();
    }
    CallResults wait(int64_t deadline) {
        autil::ScopedLock lock(_condition);
        while (_remaining) {
            const auto duration = deadline - autil::TimeUtility::monotonicTimeUs();
            if (duration <= 0) { break; }
            _condition.wait(duration);
        }
        _retired = true;
        for (size_t i = 0; i < _replies.size(); ++i) {
            if (!_delivered.count(i)) { _failures[i] = {CallFailureReason::DEADLINE, 0}; }
        }
        return {std::move(_replies), std::move(_failures)};
    }
private:
    autil::ThreadCond _condition;
    std::vector<std::shared_ptr<OperationData>> _replies;
    std::vector<CallFailure> _failures;
    std::set<size_t> _delivered;
    size_t _remaining;
    bool _retired = false;
};
} // namespace cache
} // namespace navi_sched
