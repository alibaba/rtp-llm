#pragma once

#include "SdkWriteSession.h"

namespace rtp_llm::kvcm {

enum class WriteSubmission {
    SETTLED,
    DEFERRED
};
enum class PayloadPreparation {
    READY,
    FAILED
};

// The allocation mask, rather than the requested key count, determines which
// payloads may be sent. The session remains in the publication object when
// dispatch defers completion to a worker receipt.
class KVCMWriteTransaction {
public:
    template<class Allocate,
             class Retain,
             class BeforeEmpty,
             class CloseEmpty,
             class Existing,
             class Dispatch,
             class Abort>
    auto run(size_t      key_count,
             Allocate    allocate,
             Retain      retain,
             BeforeEmpty before_empty,
             CloseEmpty  close_empty,
             Existing    existing,
             Dispatch    dispatch,
             Abort       abort) -> decltype(existing()) {
        session_ = SdkWriteSession(allocate());
        try {
            const auto rows = session_.allocatedKeys(key_count);
            retain(rows);
            if (rows.empty()) {
                session_.finish(
                    WorkerPayloadProof::Result::BUFFER_SAFE_FAILURE,
                    before_empty,
                    [&](const std::string& id, bool) { close_empty(id); },
                    [] { return false; });
                return existing();
            }
            return dispatch(rows, session_.location().locations);
        } catch (...) {
            abort(session_, std::current_exception());
            throw;
        }
    }

    SdkWriteSession& session() {
        return session_;
    }

private:
    SdkWriteSession session_;
};

}  // namespace rtp_llm::kvcm
