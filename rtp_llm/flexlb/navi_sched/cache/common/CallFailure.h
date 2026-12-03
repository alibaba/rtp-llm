#pragma once
#include <cstdint>

namespace navi_sched {
namespace cache {
enum class CallFailureReason : uint8_t { NONE, DEADLINE, STREAM_CLOSED, UNKNOWN };
struct CallFailure {
    CallFailureReason reason = CallFailureReason::NONE;
    int32_t naviError = 0;
};
inline const char *callFailureReasonName(CallFailureReason reason) {
    switch (reason) {
    case CallFailureReason::DEADLINE: return "deadline";
    case CallFailureReason::STREAM_CLOSED: return "stream_closed";
    case CallFailureReason::NONE: return "none";
    default: return "unknown";
    }
}
} // namespace cache
} // namespace navi_sched
