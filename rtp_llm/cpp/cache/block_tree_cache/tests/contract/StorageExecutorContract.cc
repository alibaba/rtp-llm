#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackendExecutor.h"

#include <stdexcept>

using namespace rtp_llm;

namespace {
class TestChannel final: public StorageTransferChannel {
public:
    bool dispatch(const StorageTransfer& work, StorageBackendExecutor::OnReceipt receive) override {
        if (stopped || reject)
            return false;
        pending = std::move(receive);
        pending({work.id, 2, BTC_REJECTED, true, {}});
        pending({work.id, 5, BTC_TIMEOUT, false, {}});
        return true;
    }
    void shutdown() noexcept override {
        stopped = true;
    }
    bool                              stopped = false, reject = true;
    StorageBackendExecutor::OnReceipt pending;
};

void check(bool value) {
    if (!value)
        throw std::runtime_error("storage executor admission or receipt contract failed");
}
}  // namespace

int main() {
    auto                               channel  = std::make_shared<TestChannel>();
    auto                               executor = makeStorageTransferExecutor(channel);
    StorageTransfer                    work{{8, 1},
                         BTC_WORK_HOST_TO_REMOTE,
                         std::chrono::steady_clock::now() + std::chrono::minutes(1),
                                            {{2, {}}, {5, {}}}};
    std::vector<StoragePayloadReceipt> receipts;
    auto receive = [&](StoragePayloadReceipt receipt) { receipts.push_back(std::move(receipt)); };
    check(!executor->submit(work, receive) && receipts.empty());
    channel->reject = false;
    check(executor->submit(work, receive) && receipts.size() == 2);
    check(receipts[0].result == BTC_REJECTED && receipts[0].safe);
    check(receipts[1].result == BTC_TIMEOUT && !receipts[1].safe);
    channel->pending({{9, 1}, 5, BTC_SUCCESS, true, {}});
    channel->pending({work.id, 7, BTC_SUCCESS, true, {}});
    channel->pending({work.id, 2, BTC_SUCCESS, true, {}});
    check(receipts.size() == 2);
    executor->shutdown();
    channel->pending({work.id, 5, BTC_SUCCESS, true, {}});
    channel->pending({work.id, 5, BTC_SUCCESS, true, {}});
    check(receipts.size() == 3 && receipts.back().safe && receipts.back().result == BTC_TIMEOUT);
    check(!executor->submit(work, receive));
}
