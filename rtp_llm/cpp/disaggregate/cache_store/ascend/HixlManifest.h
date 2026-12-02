// Copyright (c) 2026 Alibaba Cloud.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "rtp_llm/cpp/disaggregate/cache_store/MemoryUtil.h"
#include "rtp_llm/cpp/disaggregate/cache_store/RequestBlockBuffer.h"
#include "rtp_llm/cpp/disaggregate/cache_store/ascend/HixlProtocol.h"
#include "rtp_llm/cpp/disaggregate/cache_store/ascend/proto/hixl_cache_store.pb.h"

#include <chrono>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rtp_llm {

// A grant outlives the source request and publication callback. Only the peer
// that received it may release it, after its READ has physically completed.
// Deadlines and logical request cancellation never expire a grant.
// Each reader supplies a fresh instance ID on restart: a new reader ID for the
// same engine_id (ip:rdma_port) fences and evicts stale grants of the previous
// instance, and explicit reclamation runs only after link drain reaches CLOSED.
class HixlSourceGrants {
public:
    size_t                    size() const;
    std::chrono::milliseconds oldestGrantAge() const;

    // Reader-generated monotonically increasing IDs make cancellation possible
    // even when the manifest reply is lost.
    bool reserve(const std::string& reader, const std::string& engine, uint64_t transfer, uint64_t retired_through = 0);
    // Called after reserve succeeds; cancellation can retire it before publication.
    bool acquireReserved(const std::string&                               reader,
                         uint64_t                                         transfer,
                         const std::vector<std::shared_ptr<BlockBuffer>>& blocks);
    bool retire(const std::string& reader, const std::string& engine, uint64_t transfer, uint64_t retired_through = 0);
    // Reclaim all grants for an engine whose physical link has already drained to CLOSED.
    size_t                   reclaimEngine(const std::string& engine);
    std::vector<std::string> readerEngines() const;

private:
    struct ActiveGrant {
        std::vector<std::shared_ptr<BlockBuffer>> blocks;
        std::chrono::steady_clock::time_point     acquired_at{};
    };
    struct Session {
        std::string                             engine;
        uint64_t                                retired{0};
        std::set<uint64_t>                      completed;
        // Empty until publication; a retired sequence is never inserted again.
        std::unordered_map<uint64_t, ActiveGrant> active;
    };
    // This is a protocol window, not a time-based expiry of DMA leases.
    Session*
    sessionLocked(const std::string& reader, const std::string& engine, uint64_t transfer, uint64_t retired_through);

    std::unordered_map<std::string, Session>     sessions_;
    std::unordered_map<std::string, std::string> active_reader_by_engine_;
    std::unordered_set<std::string>              evicted_readers_;
    mutable std::mutex                           mutex_;
};

// Validate descriptors from a successful manifest before submitting DMA.
// The caller retains destinations through physical completion, and releases the source
// grant even if validation rejects the response (no DMA has started in that case).
std::vector<HixlTransferSlice> makeHixlReadPlan(const RequestBlockBuffer&           destination,
                                                const hixl_proto::ManifestResponse& manifest,
                                                MemoryUtil&                         memory);

}  // namespace rtp_llm
