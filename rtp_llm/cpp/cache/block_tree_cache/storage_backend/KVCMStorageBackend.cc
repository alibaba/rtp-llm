#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/KVCMStorageBackend.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"

namespace rtp_llm {

StorageMatchResult KVCMStorageBackend::matchImpl(const StorageRequest& request) {
    if (request.local_matched_blocks_num >= request.cacheKeyCount())
        return {request.local_matched_blocks_num, nullptr};
    auto match = lookup(request);
    if (match.matched_blocks_num > request.cacheKeyCount())
        throw std::runtime_error("KVCM match exceeds the requested key range");
    if (request.prefetch_notice)
        request.prefetch_notice(false);
    return match;
}

bool KVCMStorageBackend::readAsyncImpl(const StorageRequest&                           request,
                                       const std::shared_ptr<StorageBackendMatchMeta>& meta,
                                       ReadCompletion                                  done) {
    return submitRead(request, meta, [done = std::move(done)](ReadSettlement settlement) {
        done([s = std::move(settlement)] {
            block_tree_cache_detail::ScopeRollback finished([&] {
                if (s.finished)
                    s.finished();
            });
            try {
                s.collect();
                if (s.delivered)
                    s.delivered();
            } catch (...) {
                if (s.fail)
                    s.fail();
                throw;
            }
        });
    });
}

bool KVCMStorageBackend::startWriteImpl(const StorageRequest& request,
                                        WriteCompletion       done,
                                        WritePinFilter        retain_pins) {
    return submitWrite(
        request,
        [done = std::move(done)](WriteSettlement settlement) {
            done([s = std::move(settlement)](bool on_worker) {
                block_tree_cache_detail::ScopeRollback finished([&] {
                    if (s.finished)
                        s.finished();
                });
                try {
                    s.collect();
                    if (!on_worker)
                        throw StorageOperationBufferSafeFailure("KVCM publication queue is closed");
                    s.publish();
                } catch (...) {
                    if (on_worker && s.abort)
                        s.abort();
                    if (s.fail)
                        s.fail(on_worker);
                    throw;
                }
            });
        },
        std::move(retain_pins));
}

void KVCMStorageBackend::readImpl(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&) {
    throw std::logic_error("KVCM requires an owned read completion");
}
void KVCMStorageBackend::writeImpl(const StorageRequest&) {
    throw std::logic_error("KVCM requires an owned write completion");
}

}  // namespace rtp_llm
