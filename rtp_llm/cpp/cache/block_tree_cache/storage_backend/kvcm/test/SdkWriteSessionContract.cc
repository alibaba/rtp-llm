#include <cassert>
#include <utility>

#include "../SdkWriteSession.h"

namespace {
namespace sdk = kv_cache_manager;
using rtp_llm::kvcm::SdkWriteSession;
using Proof = rtp_llm::kvcm::WorkerPayloadProof::Result;

void compact_allocations() {
    SdkWriteSession prefix(sdk::WriteLocation{"id", sdk::BlockMaskOffset{2}, {{{"g", "u"}}}});
    assert(prefix.allocatedKeys(3) == std::vector<size_t>{2});
    SdkWriteSession sparse(sdk::WriteLocation{
        "id", sdk::BlockMaskVector{true, false, true, false}, {{{"g", "u"}}, {{"g", "v"}}}});
    assert((sparse.allocatedKeys(4) == std::vector<size_t>{1, 3}));
    SdkWriteSession empty(sdk::WriteLocation{"id", sdk::BlockMaskOffset{2}, {}});
    assert(empty.allocatedKeys(2).empty());
    bool malformed = false;
    try {
        (void)empty.allocatedKeys(3);
    } catch (const std::invalid_argument&) {
        malformed = true;
    }
    assert(malformed);
}

void one_terminal_owner() {
    SdkWriteSession original(sdk::WriteLocation{"lease", sdk::BlockMaskOffset{0}, {{{"g", "u"}}}});
    SdkWriteSession active(std::move(original));
    int attempts = 0;
    auto finish = [&](const std::string& id, bool success) {
        assert(id == "lease" && success);
        ++attempts;
    };
    auto confirm = [&] {
        assert(attempts == 1);
        return true;
    };
    assert(!original.finish(Proof::SUCCESS, [] {}, finish, confirm));
    assert(!active.finish(Proof::UNKNOWN, [] {}, finish, confirm));
    active.abort(Proof::UNKNOWN, [](const std::string&) { assert(false); });
    assert(active.finish(Proof::SUCCESS, [] {}, finish, confirm));
    assert(!active.finish(Proof::SUCCESS, [] {}, finish, confirm));
    assert(attempts == 1);
}

void partial_or_unknown_cleanup() {
    SdkWriteSession safe(sdk::WriteLocation{"safe", sdk::BlockMaskOffset{0}, {{{"g", "u"}}}});
    bool retired = false;
    assert(!safe.finish(Proof::BUFFER_SAFE_FAILURE,
                       [] {},
                       [&](const std::string& id, bool success) {
                           assert(id == "safe" && !success);
                           retired = true;
                       },
                       [] { assert(false); return false; }));
    assert(retired);
    safe.abort(Proof::BUFFER_SAFE_FAILURE, [](const std::string&) { assert(false); });

    SdkWriteSession unknown(sdk::WriteLocation{"unknown", sdk::BlockMaskOffset{0}, {{{"g", "u"}}}});
    unknown.abort(Proof::UNKNOWN, [](const std::string&) { assert(false); });
    unsigned aborted = 0;
    auto close = [&](const std::string& id) { assert(id == "unknown"); ++aborted; };
    unknown.abort(Proof::BUFFER_SAFE_FAILURE, close);
    unknown.abort(Proof::BUFFER_SAFE_FAILURE, close);
    assert(aborted == 1);
    assert(!unknown.finish(Proof::SUCCESS, [] {}, [](const std::string&, bool) { assert(false); }, [] { return true; }));
}

void lost_finish_reply() {
    for (bool found_exact_replica : {true, false}) {
        SdkWriteSession session(sdk::WriteLocation{"lease", sdk::BlockMaskOffset{0}, {{{"g", "uri"}}}});
        int submits = 0, lookups = 0;
        try {
            const bool published = session.finish(
                Proof::SUCCESS, [] {},
                [&](const std::string&, bool) { ++submits; throw std::runtime_error("lost finish reply"); },
                [] { assert(false); return false; },
                [&] { ++lookups; return found_exact_replica; });
            assert(found_exact_replica && published);
        } catch (const std::runtime_error&) {
            assert(!found_exact_replica);
        }
        session.abort(Proof::BUFFER_SAFE_FAILURE, [](const auto&) { assert(false); });
        assert(submits == 1 && lookups == 1);
    }
}
}  // namespace

int main() {
    compact_allocations();
    one_terminal_owner();
    partial_or_unknown_cleanup();
    lost_finish_reply();
}
