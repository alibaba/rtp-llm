#pragma once

#include <cstdint>
#include <functional>
#include <utility>

#include "rtp_llm/cpp/cache/events/KVCacheEventPublisher.h"

namespace rtp_llm::block_tree_cache_test {

class BlockDeleteTestPublisher final: public KVCacheEventPublisher {
public:
    explicit BlockDeleteTestPublisher(std::function<void(int64_t)> on_delete): on_delete_(std::move(on_delete)) {}

    bool start() noexcept override {
        return true;
    }
    void            stop() noexcept override {}
    PublisherStatus status() const noexcept override {
        return {};
    }
    PublishResult tryPublish(KVCacheEvent event) noexcept override {
        if (event.type == KVCacheEventType::BLOCK_DELETE) {
            on_delete_(event.block_key);
        }
        return PublishResult::ACCEPTED;
    }

private:
    std::function<void(int64_t)> on_delete_;
};

}  // namespace rtp_llm::block_tree_cache_test
