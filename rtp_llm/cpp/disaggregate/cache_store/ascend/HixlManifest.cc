// Copyright (c) 2026 Alibaba Cloud.
// SPDX-License-Identifier: Apache-2.0

#include "rtp_llm/cpp/disaggregate/cache_store/ascend/HixlManifest.h"
#include "rtp_llm/cpp/disaggregate/cache_store/ascend/HixlMetrics.h"

#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rtp_llm {

size_t HixlSourceGrants::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t                      count = 0;
    for (const auto& session : sessions_) {
        for (const auto& active : session.second.active) {
            count += !active.second.blocks.empty();
        }
    }
    return count;
}

std::chrono::milliseconds HixlSourceGrants::oldestGrantAge() const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto                        oldest = std::chrono::steady_clock::time_point::max();
    for (const auto& session : sessions_) {
        for (const auto& active : session.second.active) {
            if (!active.second.blocks.empty() && active.second.acquired_at < oldest) {
                oldest = active.second.acquired_at;
            }
        }
    }
    if (oldest == std::chrono::steady_clock::time_point::max()) {
        return std::chrono::milliseconds(0);
    }
    const auto now = std::chrono::steady_clock::now();
    return now > oldest ? std::chrono::duration_cast<std::chrono::milliseconds>(now - oldest) :
                          std::chrono::milliseconds(0);
}

HixlSourceGrants::Session* HixlSourceGrants::sessionLocked(const std::string& reader,
                                                           const std::string& engine,
                                                           uint64_t           transfer,
                                                           uint64_t           retired_through) {
    auto it = sessions_.find(reader);
    if (it == sessions_.end()) {
        if (transfer <= retired_through || transfer - retired_through > kHixlTransferWindow) {
            return nullptr;
        }
        // A restarted source has no grants. Resume from the reader's
        // acknowledged watermark, retaining lower in-flight IDs when
        // RPCs arrive out of order. Never advance an existing session.
        it = sessions_.emplace(reader, Session{engine, retired_through, {}, {}}).first;
        active_reader_by_engine_[engine] = reader;
    }
    auto& session = it->second;
    if (session.engine != engine) {
        return nullptr;
    }
    if (retired_through > session.retired) {
        uint64_t safe_watermark = retired_through;
        for (const auto& entry : session.active) {
            if (entry.first > session.retired && entry.first <= safe_watermark) {
                // Never skip an active/reserved transfer that may still hold a live DMA grant.
                safe_watermark = entry.first - 1;
            }
        }
        if (safe_watermark > session.retired) {
            session.retired = safe_watermark;
            session.completed.erase(session.completed.begin(), session.completed.upper_bound(session.retired));
            while (session.completed.erase(session.retired + 1)) {
                ++session.retired;
            }
        }
    }
    if (transfer > session.retired && transfer - session.retired > kHixlTransferWindow) {
        return nullptr;
    }
    return &session;
}

bool HixlSourceGrants::reserve(const std::string& reader,
                               const std::string& engine,
                               uint64_t           transfer,
                               uint64_t           retired_through) {
    // Destroy evicted block leases outside mutex_ to avoid lock inversion with allocators.
    std::vector<std::shared_ptr<BlockBuffer>> evicted;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (evicted_readers_.count(reader) != 0) {
            return false;
        }
        if (sessions_.find(reader) == sessions_.end()) {
            if (transfer <= retired_through || transfer - retired_through > kHixlTransferWindow) {
                return false;
            }
            // A fresh reader instance ID on the same engine_id (ip:rdma_port) proves
            // the previous process bound to that endpoint has restarted; evict its grants.
            auto prev = active_reader_by_engine_.find(engine);
            if (prev != active_reader_by_engine_.end() && prev->second != reader) {
                auto old_it = sessions_.find(prev->second);
                if (old_it != sessions_.end()) {
                    for (auto& grant : old_it->second.active) {
                        evicted.insert(evicted.end(),
                                       std::make_move_iterator(grant.second.blocks.begin()),
                                       std::make_move_iterator(grant.second.blocks.end()));
                    }
                    evicted_readers_.insert(old_it->first);
                    sessions_.erase(old_it);
                }
            }
        }
        auto* session = sessionLocked(reader, engine, transfer, retired_through);
        return session && transfer > session->retired && session->completed.count(transfer) == 0
               && session->active.try_emplace(transfer).second;
    }
}

bool HixlSourceGrants::acquireReserved(const std::string&                               reader,
                                       uint64_t                                         transfer,
                                       const std::vector<std::shared_ptr<BlockBuffer>>& blocks) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto                        session_it = sessions_.find(reader);
    if (session_it == sessions_.end()) {
        return false;
    }
    auto active = session_it->second.active.find(transfer);
    if (active == session_it->second.active.end()) {
        return false;
    }
    active->second.blocks      = blocks;
    active->second.acquired_at = std::chrono::steady_clock::now();
    size_t count               = 0;
    for (const auto& s : sessions_) {
        for (const auto& a : s.second.active) {
            count += !a.second.blocks.empty();
        }
    }
    HixlTransferMetrics::instance().setActiveSourceGrants(count);
    return true;
}

bool HixlSourceGrants::retire(const std::string& reader,
                              const std::string& engine,
                              uint64_t           transfer,
                              uint64_t           retired_through) {
    // Allocator release may acquire other locks. Destroy pages outside our mutex.
    std::vector<std::shared_ptr<BlockBuffer>> retired;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (evicted_readers_.count(reader) != 0) {
            return true;
        }
        auto prev = active_reader_by_engine_.find(engine);
        if (sessions_.find(reader) == sessions_.end() && prev != active_reader_by_engine_.end()
            && prev->second != reader) {
            // Stale release for a superseded reader instance; already reclaimed.
            return true;
        }
        auto* session = sessionLocked(reader, engine, transfer, retired_through);
        if (!session) {
            return false;
        }
        if (transfer <= session->retired || session->completed.count(transfer)) {
            return true;
        }
        auto it = session->active.find(transfer);
        if (it != session->active.end()) {
            retired = std::move(it->second.blocks);
            session->active.erase(it);
        }
        session->completed.insert(transfer);
        while (session->completed.erase(session->retired + 1)) {
            ++session->retired;
        }
        size_t count = 0;
        for (const auto& s : sessions_) {
            for (const auto& a : s.second.active) {
                count += !a.second.blocks.empty();
            }
        }
        HixlTransferMetrics::instance().setActiveSourceGrants(count);
    }
    return true;
}

size_t HixlSourceGrants::reclaimEngine(const std::string& engine) {
    std::vector<std::shared_ptr<BlockBuffer>> reclaimed;
    size_t                                    reclaimed_grants = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = sessions_.begin(); it != sessions_.end();) {
            if (it->second.engine == engine) {
                for (auto& grant : it->second.active) {
                    if (!grant.second.blocks.empty()) {
                        ++reclaimed_grants;
                        reclaimed.insert(reclaimed.end(),
                                         std::make_move_iterator(grant.second.blocks.begin()),
                                         std::make_move_iterator(grant.second.blocks.end()));
                    }
                }
                evicted_readers_.insert(it->first);
                it = sessions_.erase(it);
            } else {
                ++it;
            }
        }
        active_reader_by_engine_.erase(engine);
    }
    return reclaimed_grants;
}

std::vector<std::string> HixlSourceGrants::readerEngines() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::set<std::string>       unique;
    for (const auto& item : sessions_) {
        unique.insert(item.second.engine);
    }
    return {unique.begin(), unique.end()};
}

namespace {

void validateRegion(const hixl_proto::Block& block) {
    const auto limit = std::numeric_limits<uintptr_t>::max();
    const auto base  = block.region_address();
    const auto bytes = block.region_bytes();
    if (!block.region_id() || !base || !bytes || bytes > limit - base || block.address() < base
        || block.address() - base >= bytes || !block.bytes() || block.bytes() > bytes - (block.address() - base)) {
        throw std::invalid_argument("HIXL manifest block lies outside its registered region");
    }
}

void checkRegionIdentity(const hixl_proto::Block& block, std::unordered_map<uint64_t, HixlMemoryRegion>& regions) {
    const auto region = HixlMemoryRegion{block.region_address(), block.region_bytes(), block.region_id()};
    const auto result = regions.emplace(region.id, region);
    if (!result.second
        && (result.first->second.address != region.address || result.first->second.bytes != region.bytes)) {
        throw std::invalid_argument("HIXL manifest reuses a registration ID for different regions");
    }
}

}  // namespace

std::vector<HixlTransferSlice> makeHixlReadPlan(const RequestBlockBuffer&           destination,
                                                const hixl_proto::ManifestResponse& manifest,
                                                MemoryUtil&                         memory) {
    if (manifest.engine_id().empty() || manifest.source_instance().empty()) {
        throw std::invalid_argument("HIXL manifest requires a source engine and instance");
    }
    auto blocks = destination.getBlocks();
    if (blocks.size() != static_cast<size_t>(manifest.blocks_size())) {
        throw std::invalid_argument("HIXL manifest block count does not match destination");
    }
    std::unordered_map<uint64_t, HixlMemoryRegion> regions;
    std::vector<HixlTransferSlice>                 slices;
    slices.reserve(blocks.size());
    for (const auto& remote : manifest.blocks()) {
        auto it = blocks.find(remote.key());
        if (it == blocks.end() || remote.bytes() != it->second->len) {
            throw std::invalid_argument("HIXL manifest key/length mismatch");
        }
        validateRegion(remote);
        checkRegionIdentity(remote, regions);
        const auto& local   = *it->second;
        const auto  address = reinterpret_cast<uintptr_t>(local.addr.get());
        if (!memory.isMemoryMr(local.addr.get(), local.len, local.gpu_mem, local.adopted)) {
            throw std::invalid_argument("HIXL read destination is not registered");
        }
        slices.push_back({address, remote.address(), local.len});
        blocks.erase(it);
    }
    // Core adapter preserves one descriptor per cache block.
    return slices;
}

}  // namespace rtp_llm
