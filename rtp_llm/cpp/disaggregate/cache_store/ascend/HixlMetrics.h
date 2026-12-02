// Copyright (c) 2026 Alibaba Cloud.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>
#include <sstream>
#include <string>

namespace rtp_llm {

// Process-wide lock-free counters for Ascend HIXL KV transfer observability.
class HixlTransferMetrics {
public:
    static HixlTransferMetrics& instance() {
        static HixlTransferMetrics metrics;
        return metrics;
    }

    void recordLoadComplete(bool ok, uint64_t bytes, uint64_t blocks, uint64_t latency_us) {
        if (ok) {
            transfer_requests_ok_.fetch_add(1, std::memory_order_relaxed);
            transfer_bytes_total_.fetch_add(bytes, std::memory_order_relaxed);
            transfer_blocks_total_.fetch_add(blocks, std::memory_order_relaxed);
            transfer_latency_us_sum_.fetch_add(latency_us, std::memory_order_relaxed);
            uint64_t prev = transfer_latency_us_max_.load(std::memory_order_relaxed);
            while (latency_us > prev
                   && !transfer_latency_us_max_.compare_exchange_weak(
                       prev, latency_us, std::memory_order_relaxed, std::memory_order_relaxed)) {}
        } else {
            transfer_requests_failed_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void recordChecksumResult(uint64_t matched_blocks, uint64_t failed_blocks) {
        if (matched_blocks > 0) {
            checksum_verified_blocks_total_.fetch_add(matched_blocks, std::memory_order_relaxed);
        }
        if (failed_blocks > 0) {
            checksum_failed_blocks_total_.fetch_add(failed_blocks, std::memory_order_relaxed);
        }
    }

    void setActiveSourceGrants(uint64_t count) {
        source_grants_active_.store(count, std::memory_order_relaxed);
    }

    void setDeferredReleasesPending(uint64_t count) {
        deferred_releases_pending_.store(count, std::memory_order_relaxed);
    }

    void resetForTest() {
        transfer_requests_ok_.store(0, std::memory_order_relaxed);
        transfer_requests_failed_.store(0, std::memory_order_relaxed);
        transfer_bytes_total_.store(0, std::memory_order_relaxed);
        transfer_blocks_total_.store(0, std::memory_order_relaxed);
        transfer_latency_us_sum_.store(0, std::memory_order_relaxed);
        transfer_latency_us_max_.store(0, std::memory_order_relaxed);
        checksum_verified_blocks_total_.store(0, std::memory_order_relaxed);
        checksum_failed_blocks_total_.store(0, std::memory_order_relaxed);
        source_grants_active_.store(0, std::memory_order_relaxed);
        deferred_releases_pending_.store(0, std::memory_order_relaxed);
    }

    std::string formatPrometheus() const {
        std::ostringstream out;
        out << "# HELP rtp_llm_hixl_transfer_requests_total Total HIXL KV load requests by status\n"
            << "# TYPE rtp_llm_hixl_transfer_requests_total counter\n"
            << "rtp_llm_hixl_transfer_requests_total{status=\"ok\"} "
            << transfer_requests_ok_.load(std::memory_order_relaxed) << "\n"
            << "rtp_llm_hixl_transfer_requests_total{status=\"failed\"} "
            << transfer_requests_failed_.load(std::memory_order_relaxed) << "\n"
            << "# HELP rtp_llm_hixl_transfer_bytes_total Total KV bytes transferred via HIXL READ\n"
            << "# TYPE rtp_llm_hixl_transfer_bytes_total counter\n"
            << "rtp_llm_hixl_transfer_bytes_total " << transfer_bytes_total_.load(std::memory_order_relaxed) << "\n"
            << "# HELP rtp_llm_hixl_transfer_blocks_total Total KV blocks transferred via HIXL READ\n"
            << "# TYPE rtp_llm_hixl_transfer_blocks_total counter\n"
            << "rtp_llm_hixl_transfer_blocks_total " << transfer_blocks_total_.load(std::memory_order_relaxed) << "\n"
            << "# HELP rtp_llm_hixl_transfer_latency_us_sum Cumulative HIXL KV load latency in microseconds\n"
            << "# TYPE rtp_llm_hixl_transfer_latency_us_sum counter\n"
            << "rtp_llm_hixl_transfer_latency_us_sum " << transfer_latency_us_sum_.load(std::memory_order_relaxed)
            << "\n"
            << "# HELP rtp_llm_hixl_transfer_latency_us_max Maximum observed HIXL KV load latency in microseconds\n"
            << "# TYPE rtp_llm_hixl_transfer_latency_us_max gauge\n"
            << "rtp_llm_hixl_transfer_latency_us_max " << transfer_latency_us_max_.load(std::memory_order_relaxed)
            << "\n"
            << "# HELP rtp_llm_hixl_checksum_verified_blocks_total Total KV blocks passing CRC32 checksum check\n"
            << "# TYPE rtp_llm_hixl_checksum_verified_blocks_total counter\n"
            << "rtp_llm_hixl_checksum_verified_blocks_total "
            << checksum_verified_blocks_total_.load(std::memory_order_relaxed) << "\n"
            << "# HELP rtp_llm_hixl_checksum_failed_blocks_total Total KV blocks failing CRC32 checksum check\n"
            << "# TYPE rtp_llm_hixl_checksum_failed_blocks_total counter\n"
            << "rtp_llm_hixl_checksum_failed_blocks_total "
            << checksum_failed_blocks_total_.load(std::memory_order_relaxed) << "\n"
            << "# HELP rtp_llm_hixl_source_grants_active Currently pinned HIXL source grants\n"
            << "# TYPE rtp_llm_hixl_source_grants_active gauge\n"
            << "rtp_llm_hixl_source_grants_active " << source_grants_active_.load(std::memory_order_relaxed) << "\n"
            << "# HELP rtp_llm_hixl_deferred_releases_pending Deferred HIXL release sequences pending retry\n"
            << "# TYPE rtp_llm_hixl_deferred_releases_pending gauge\n"
            << "rtp_llm_hixl_deferred_releases_pending "
            << deferred_releases_pending_.load(std::memory_order_relaxed) << "\n";
        return out.str();
    }

private:
    std::atomic<uint64_t> transfer_requests_ok_{0};
    std::atomic<uint64_t> transfer_requests_failed_{0};
    std::atomic<uint64_t> transfer_bytes_total_{0};
    std::atomic<uint64_t> transfer_blocks_total_{0};
    std::atomic<uint64_t> transfer_latency_us_sum_{0};
    std::atomic<uint64_t> transfer_latency_us_max_{0};
    std::atomic<uint64_t> checksum_verified_blocks_total_{0};
    std::atomic<uint64_t> checksum_failed_blocks_total_{0};
    std::atomic<uint64_t> source_grants_active_{0};
    std::atomic<uint64_t> deferred_releases_pending_{0};
};

}  // namespace rtp_llm
