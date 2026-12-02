#include "StorageBackendExecutor.h"

#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <utility>

namespace rtp_llm {
namespace {

// A callback captures this submission, so a reply cannot target a new
// instance or a later allocation even if the engine reuses its slot number.
class Submission {
public:
    Submission(const StorageTransfer& transfer, StorageBackendExecutor::OnReceipt receive):
        id_(transfer.id), receive_(std::move(receive)) {
        for (const auto& rank : transfer.ranks) {
            if (!states_.try_emplace(rank.participant).second) {
                throw std::invalid_argument("storage transfer contains a duplicate participant");
            }
        }
    }

    void report(StoragePayloadReceipt receipt) {
        std::unique_lock lock(mutex_);
        auto             found = states_.find(receipt.participant);
        if (receipt.id.instance != id_.instance || receipt.id.operation != id_.operation || found == states_.end())
            return;
        auto& state = found->second;
        if (state.safe || (state.reported && !receipt.safe))
            return;
        if (state.reported && state.result != BTC_SUCCESS)
            receipt.result = state.result;
        state = {true, receipt.safe, receipt.result};
        pending_.push_back(std::move(receipt));
        deliver(lock);
    }

    void admitted() {
        std::unique_lock lock(mutex_);
        admitted_ = true;
        deliver(lock);
    }

private:
    void deliver(std::unique_lock<std::mutex>& lock) {
        if (!admitted_ || delivering_)
            return;
        delivering_ = true;
        while (!pending_.empty()) {
            std::vector<StoragePayloadReceipt> batch;
            batch.swap(pending_);
            lock.unlock();
            for (auto& receipt : batch)
                receive_(std::move(receipt));
            lock.lock();
        }
        delivering_ = false;
    }
    struct RankState {
        bool       reported = false;
        bool       safe     = false;
        btc_result result   = 0;
    };
    btc_operation                      id_;
    StorageBackendExecutor::OnReceipt  receive_;
    std::map<uint32_t, RankState>      states_;
    std::mutex                         mutex_;
    bool                               admitted_   = false;
    bool                               delivering_ = false;
    std::vector<StoragePayloadReceipt> pending_;
};

class RankExecutor final: public StorageBackendExecutor {
public:
    explicit RankExecutor(std::shared_ptr<StorageTransferChannel> channel): channel_(std::move(channel)) {}

    bool submit(StorageTransfer transfer, OnReceipt receive) override {
        if (transfer.ranks.empty() || !receive)
            throw std::invalid_argument("storage transfer requires participants and a receipt callback");
        if (std::chrono::steady_clock::now() >= transfer.deadline)
            return false;
        auto operation = std::make_shared<Submission>(transfer, std::move(receive));
        try {
            if (!channel_->dispatch(
                    transfer, [operation](StoragePayloadReceipt receipt) { operation->report(std::move(receipt)); }))
                return false;
        } catch (...) {
            for (const auto& rank : transfer.ranks)
                operation->report({transfer.id, rank.participant, BTC_FAILED, false, {}});
        }
        operation->admitted();
        return true;
    }

    void shutdown() noexcept override {
        channel_->shutdown();
    }

private:
    std::shared_ptr<StorageTransferChannel> channel_;
};

}  // namespace

std::unique_ptr<StorageBackendExecutor> makeStorageTransferExecutor(std::shared_ptr<StorageTransferChannel> channel) {
    if (!channel)
        throw std::invalid_argument("storage transfer requires a rank channel");
    return std::make_unique<RankExecutor>(std::move(channel));
}
uint64_t newStorageInstance() {
    std::random_device random;
    uint64_t           id = 0;
    while (!id)
        id = (uint64_t(random()) << 32) ^ random();
    return id;
}

}  // namespace rtp_llm
