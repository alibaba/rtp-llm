#pragma once

#include <atomic>
#include <functional>
#include <stdexcept>
#include <string>
#include <memory>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/cache/LinearChunkState.h"

namespace rtp_llm {

struct ServingPrefix;

struct ForwardCacheOwners {
    struct Chunk {
        Chunk(std::shared_ptr<LinearChunkState> owner, LinearChunkState::Write ticket,
              size_t model_row = 0, std::string group_tag = {}):
            state(std::move(owner)), write(std::move(ticket)), row(model_row), tag(std::move(group_tag)) {}

        std::shared_ptr<LinearChunkState> state;
        LinearChunkState::Write write;
        size_t                  row = 0;
        std::string             tag;
        std::optional<size_t>   accepted_end;
        bool                    checkpoint_ready = false;
        size_t                  checkpoint_stride = 0;
    };

    std::vector<std::shared_ptr<const ServingPrefix>> prefixes;
    std::vector<Chunk> chunks;
    std::vector<std::shared_ptr<void>> copy_destinations;
    ForwardCacheOwners* next = nullptr;
};

class ForwardCacheQuarantine {
public:
    void retain(std::unique_ptr<ForwardCacheOwners> owners) noexcept {
        auto* node = owners.release();
        node->next = head_.load(std::memory_order_relaxed);
        while (!head_.compare_exchange_weak(node->next, node, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }

    // Only the owner that establishes device quiescence may release these.
    // An undrained process-lifetime quarantine must outlive the executor and pools.
    void releaseAfterDeviceQuiescence() noexcept {
        auto* node = head_.exchange(nullptr, std::memory_order_acquire);
        while (node) {
            auto* next = node->next;
            for (const auto& chunk : node->chunks) {
                chunk.state->complete(chunk.write.ticket, false, false);
            }
            delete node;
            node = next;
        }
    }

private:
    std::atomic<ForwardCacheOwners*> head_{nullptr};
};

class ForwardCacheCompletion {
public:
    ForwardCacheCompletion(const std::vector<std::shared_ptr<const ServingPrefix>>& prefixes,
                           std::function<void()> fence,
                           ForwardCacheQuarantine& quarantine):
        fence_(std::move(fence)), quarantine_(quarantine) {
        if (!prefixes.empty()) {
            owners().prefixes = prefixes;
        }
    }

    ForwardCacheOwners& owners() {
        if (!owners_) {
            owners_ = std::make_unique<ForwardCacheOwners>();
        }
        return *owners_;
    }

    // Validate the entire batch before staging any frontier. Until finish(true)
    // a rejected phase or lost fence rolls back every pending bank.
    bool setAccepted(const int32_t* counts, size_t rows) {
        if (!owners_) {
            return true;
        }
        for (const auto& chunk : owners_->chunks) {
            if (chunk.row >= rows || counts[chunk.row] < 0
                || static_cast<size_t>(counts[chunk.row]) > chunk.write.end - chunk.write.begin) {
                return false;
            }
        }
        for (auto& chunk : owners_->chunks) {
            chunk.accepted_end = chunk.write.begin + counts[chunk.row];
        }
        return true;
    }

    void fence() {
        if (!owners_ || fenced_) {
            return;
        }
        try {
            fence_();
            fenced_ = true;
        } catch (...) {
            quarantine_.retain(std::move(owners_));
            throw;
        }
    }

    void finish(bool success) {
        finishRows([success](size_t) { return success; });
    }

    // Settle each model row on its own verdict. A sibling row's forward error
    // or failed Main seal must leave a fully successful row exactly where
    // finish(true) would, and must still roll its own bank back completely.
    void finishRows(const std::function<bool(size_t)>& row_committed) {
        fence();
        auto pending = std::move(owners_);
        if (!pending) {
            return;
        }
        for (const auto& chunk : pending->chunks) {
            const bool success = row_committed(chunk.row);
            if (success && chunk.accepted_end) {
                chunk.state->completeAccepted(chunk.write.ticket, *chunk.accepted_end, chunk.checkpoint_ready);
            } else {
                chunk.state->complete(chunk.write.ticket, success, success && static_cast<bool>(chunk.write.checkpoint));
            }
        }
    }

    ~ForwardCacheCompletion() noexcept {
        try {
            finish(false);
        } catch (...) {
            // Unwinding cannot report a second error. The failed fence has
            // already moved all owners to quarantine.
        }
    }

private:
    std::function<void()> fence_;
    ForwardCacheQuarantine& quarantine_;
    std::unique_ptr<ForwardCacheOwners> owners_;
    bool fenced_ = false;
};

}  // namespace rtp_llm
