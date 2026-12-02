#pragma once

#include "BlockTreeCacheCInternal.h"
#include "load/HostMatchContext.h"

#include <functional>
#include <optional>

namespace rtp_llm::c_api {

// Entries are unique by native group and key row. Blocks are the exact
// Device targets from bind, including independent checkpoint/window rows.
struct OverlapTarget {
    size_t group;
    size_t row;
    BlockIdList blocks;
    bool ready;
    bool local;
    bool recovery;
    bool from_remote;
    bool copied = false;
    uint64_t source_node = 0;
    uint64_t source_generation = 0;
};

// Advanced only by the serial C API thread. Native contexts and the remote
// read keep their own DMA leases when this request cancels.
class BoundOverlap {
public:
    using RemoteResult = std::optional<std::shared_ptr<HostPrefetchMatch>>;
    using Collect = std::function<RemoteResult()>;

    BoundOverlap(btc_cache& cache, uint64_t request, BlockTreeKeys keys, uint64_t ready, uint64_t local,
                 uint64_t recovery, std::vector<OverlapTarget> targets, std::shared_ptr<LoadAsyncContext> local_load,
                 std::shared_ptr<LoadAsyncContext> extension, std::shared_ptr<HostPrefetchPreview> preview,
                 Collect collect, std::shared_ptr<HostMatchContext> workflow);
    ~BoundOverlap();
    BoundOverlap(const BoundOverlap&) = delete;

    void start();
    // Returns true if another pass after the native work queue drains may
    // make progress. A terminal result is observable exactly once by owner.
    bool advance();
    bool finished() const { return finished_; }

private:
    bool startRemote(const std::shared_ptr<HostPrefetchMatch>& confirmed);
    void finish(bool recovery_ok, bool local_ok);

    btc_cache& cache_;
    uint64_t request_;
    BlockTreeKeys keys_;
    uint64_t ready_, local_, recovery_;
    std::vector<OverlapTarget> targets_;
    std::map<std::pair<size_t, size_t>, OverlapTarget*> remote_targets_;
    std::shared_ptr<LoadAsyncContext> local_load_, extension_, remote_load_;
    std::shared_ptr<HostPrefetchPreview> preview_;
    Collect collect_;
    std::shared_ptr<HostMatchContext> workflow_;
    bool local_only_;
    bool remote_failed_ = false;
    bool finished_ = false;
};

void advanceBoundOverlaps(btc_cache& cache);
}  // namespace rtp_llm::c_api
