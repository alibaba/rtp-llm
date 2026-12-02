#pragma once

#include "block_tree_cache.h"

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rtp_llm {

// One operation can touch several ranks. Only the memory owner resolves a
// logical page to a pointer or a registered SDK handle.
struct StoragePageRef {
    std::string  tag;
    btc_position position;
    btc_page     page;
};

struct StorageSegment {
    std::string location;
    std::string spec;
    // Packed locations can address multiple tags/blocks on a single rank.
    std::vector<StoragePageRef> pages;
    std::string                 verification;
};

struct RankStorageTransfer {
    uint32_t                    participant;
    std::vector<StorageSegment> segments;
};

struct StorageTransfer {
    btc_operation                         id;
    btc_work_kind                         direction;
    std::chrono::steady_clock::time_point deadline;
    std::vector<RankStorageTransfer>      ranks;
};

// A worker may return a replacement URI and evidence needed to commit a
// write. The receipt is bound to the immutable segments in the submitted
// rank command, in order. Only the backend decides whether to publish.
struct StorageWriteEvidence {
    std::string location;
    std::string verification;
};

struct StoragePayloadReceipt {
    btc_operation                     id;
    uint32_t                          participant;
    btc_result                        result;
    bool                              safe;
    std::vector<StorageWriteEvidence> written;
};

class StorageBackendExecutor {
public:
    using OnReceipt                   = std::function<void(StoragePayloadReceipt)>;
    virtual ~StorageBackendExecutor() = default;
    // A false return proves that no participant received the operation.
    // After any possible delivery the executor owns settlement for all ranks,
    // including explicit safe refusals for ranks it did not contact.
    virtual bool submit(StorageTransfer transfer, OnReceipt receive) = 0;
    virtual void shutdown() noexcept                                 = 0;
};

// A broadcast may use one RPC batch or multiple independent connections.
// After possible delivery the channel reports each participant's disposition,
// including safe rejection for ranks it skipped. Receipts can arrive inline.
class StorageTransferChannel {
public:
    virtual ~StorageTransferChannel()                                                                 = default;
    virtual bool dispatch(const StorageTransfer& transfer, StorageBackendExecutor::OnReceipt receive) = 0;
    virtual void shutdown() noexcept                                                                  = 0;
};

std::unique_ptr<StorageBackendExecutor> makeStorageTransferExecutor(std::shared_ptr<StorageTransferChannel> channel);
uint64_t                                newStorageInstance();

}  // namespace rtp_llm
