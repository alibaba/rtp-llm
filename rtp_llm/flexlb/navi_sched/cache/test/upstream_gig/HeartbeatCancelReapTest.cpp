#include "aios/network/gig/multi_call/new_heartbeat/HeartbeatServerManager.h"
#include "aios/network/gig/multi_call/new_heartbeat/HeartbeatServerStream.h"
#include "aios/network/gig/multi_call/new_heartbeat/HeartbeatServerStreamQueue.h"
#include "unittest/unittest.h"
#include <atomic>
#include <chrono>
#include <thread>
#include <set>
#include <vector>

namespace multi_call {
static bool waitEmpty(const std::shared_ptr<HeartbeatServerStreamQueue> &queue) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!queue->isEmpty() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    return queue->isEmpty();
}
static void cancel(const HeartbeatServerStreamPtr &stream) {
    GigStreamMessage message;
    stream->receiveCancel(message, MULTI_CALL_ERROR_NONE);
}
static HeartbeatServerStreamPtr stream(const std::shared_ptr<HeartbeatServerManager> &manager) {
    return std::make_shared<HeartbeatServerStream>(manager);
}
TEST(HeartbeatCancelReapTest, cancelBeforeAddAndOwnerBinding) {
    auto manager = std::make_shared<HeartbeatServerManager>();
    auto queue = std::make_shared<HeartbeatServerStreamQueue>(1);
    ASSERT_TRUE(queue->init());
    auto value = stream(manager);
    cancel(value);
    queue->addStream(value);
    value->setOwnerQueue(queue);
    ASSERT_TRUE(waitEmpty(queue));
    queue->stop();
}
TEST(HeartbeatCancelReapTest, cancelBetweenInsertionAndOwnerBinding) {
    auto manager = std::make_shared<HeartbeatServerManager>();
    auto queue = std::make_shared<HeartbeatServerStreamQueue>(1);
    ASSERT_TRUE(queue->init());
    auto value = stream(manager);
    queue->addStream(value);
    cancel(value);
    value->setOwnerQueue(queue);
    ASSERT_TRUE(waitEmpty(queue));
    queue->stop();
}
TEST(HeartbeatCancelReapTest, notifyBeforeWorkerWaitIsNotLost) {
    auto manager = std::make_shared<HeartbeatServerManager>();
    auto queue = std::make_shared<HeartbeatServerStreamQueue>(1);
    auto value = stream(manager);
    queue->addStream(value);
    value->setOwnerQueue(queue);
    cancel(value);
    ASSERT_TRUE(queue->init());
    ASSERT_TRUE(waitEmpty(queue));
    queue->stop();
}
TEST(HeartbeatCancelReapTest, activeStreamSurvivesCancelledPeer) {
    auto manager = std::make_shared<HeartbeatServerManager>();
    auto queue = std::make_shared<HeartbeatServerStreamQueue>(1);
    ASSERT_TRUE(queue->init());
    auto active = stream(manager), closed = stream(manager);
    queue->addStream(active); active->setOwnerQueue(queue);
    queue->addStream(closed); closed->setOwnerQueue(queue);
    ASSERT_NE(active->getClientId(), closed->getClientId());
    ASSERT_EQ(2u, queue->getStreamMap()->size());
    cancel(closed);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (queue->getStreamMap()->size()!=1 && std::chrono::steady_clock::now()<deadline) { std::this_thread::yield(); }
    ASSERT_EQ(1u, queue->getStreamMap()->size());
    ASSERT_TRUE(queue->getStreamMap()->count(active->getClientId()));
    queue->stop();
}
TEST(HeartbeatCancelReapTest, concurrentAddCancelAndFlushDoesNotLoseUpdates) {
    auto manager = std::make_shared<HeartbeatServerManager>();
    auto queue = std::make_shared<HeartbeatServerStreamQueue>(1);
    ASSERT_TRUE(queue->init());
    auto active = stream(manager); queue->addStream(active); active->setOwnerQueue(queue);
    std::vector<HeartbeatServerStreamPtr> values;
    std::set<int64_t> ids{active->getClientId()};
    for (size_t i=0;i<256;++i) {
        values.push_back(stream(manager));
        ASSERT_TRUE(ids.insert(values.back()->getClientId()).second);
    }
    auto add = [&](size_t begin) {
        for(size_t i=begin;i<begin+128;++i) {
            queue->addStream(values[i]); values[i]->setOwnerQueue(queue);
        }
    };
    std::thread first(add,0), second(add,128); first.join(); second.join();
    ASSERT_EQ(257u,queue->getStreamMap()->size());
    auto close = [&](size_t begin) {
        for(size_t i=begin;i<begin+128;++i) { cancel(values[i]); cancel(values[i]); }
    };
    std::thread closeFirst(close,0), closeSecond(close,128); closeFirst.join(); closeSecond.join();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (queue->getStreamMap()->size()!=1 && std::chrono::steady_clock::now()<deadline) { std::this_thread::yield(); }
    ASSERT_EQ(1u,queue->getStreamMap()->size());
    ASSERT_TRUE(queue->getStreamMap()->count(active->getClientId()));
    queue->stop();
}
TEST(HeartbeatCancelReapTest, producerAndCancellationOverlapPreservesExactHealthySet) {
    auto manager = std::make_shared<HeartbeatServerManager>();
    auto queue = std::make_shared<HeartbeatServerStreamQueue>(1);
    ASSERT_TRUE(queue->init());
    std::set<int64_t> healthyIds, allIds;
    std::vector<HeartbeatServerStreamPtr> healthy, transient;
    for (size_t i=0;i<32;++i) {
        auto value = stream(manager); healthy.push_back(value);
        ASSERT_TRUE(healthyIds.insert(value->getClientId()).second);
        ASSERT_TRUE(allIds.insert(value->getClientId()).second);
        queue->addStream(value); value->setOwnerQueue(queue);
    }
    constexpr size_t count = 256;
    std::atomic<size_t> inserted{0}, cancelled{0};
    for (size_t i=0;i<count;++i) {
        transient.push_back(stream(manager));
        ASSERT_TRUE(allIds.insert(transient.back()->getClientId()).second);
    }
    std::thread producer([&] {
        for (size_t i=0;i<count;++i) {
            queue->addStream(transient[i]); transient[i]->setOwnerQueue(queue);
            inserted.store(i+1);
            // Force cancellation while the producer still has more insertions.
            if (i==0) { while (cancelled.load()==0) { std::this_thread::yield(); } }
        }
    });
    std::thread consumer([&] {
        for (size_t i=0;i<count;++i) {
            while (inserted.load()<=i) { std::this_thread::yield(); }
            cancel(transient[i]); cancel(transient[i]); cancelled.store(i+1);
        }
    });
    producer.join(); consumer.join();
    ASSERT_EQ(count, inserted.load()); ASSERT_EQ(count, cancelled.load());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (queue->getStreamMap()->size()!=healthyIds.size() && std::chrono::steady_clock::now()<deadline) {
        std::this_thread::yield();
    }
    std::set<int64_t> actualIds;
    for (const auto &entry : *queue->getStreamMap()) { actualIds.insert(entry.first); }
    ASSERT_EQ(healthyIds, actualIds);
    queue->stop();
}
TEST(HeartbeatCancelReapTest, lateCancelAndAddAfterStopCannotResurrectQueue) {
    auto manager = std::make_shared<HeartbeatServerManager>();
    auto queue = std::make_shared<HeartbeatServerStreamQueue>(1);
    ASSERT_TRUE(queue->init());
    auto value = stream(manager); queue->addStream(value); value->setOwnerQueue(queue);
    queue->stop(); cancel(value); queue->addStream(value);
    ASSERT_TRUE(queue->isEmpty());
    std::weak_ptr<HeartbeatServerStreamQueue> weak = queue;
    queue.reset();
    ASSERT_TRUE(weak.expired());
    cancel(value);
}
}

namespace multi_call {
TEST(HeartbeatCancelReapTest, staleFlushNeverDeletesReplacementInstance) {
    auto manager = std::make_shared<HeartbeatServerManager>();
    auto queue = std::make_shared<HeartbeatServerStreamQueue>(1);
    auto old = stream(manager), replacement = stream(manager);
    // Production IDs monotonically increase; force reuse to verify identity guard.
    replacement->_clientId = old->_clientId;
    queue->addStream(old); old->setOwnerQueue(queue); cancel(old);
    queue->addStream(replacement); replacement->setOwnerQueue(queue);
    queue->removeStream({old});
    ASSERT_EQ(1u, queue->getStreamMap()->size());
    ASSERT_EQ(replacement,queue->getStreamMap()->at(replacement->getClientId()));
    ASSERT_TRUE(queue->init());
    queue->stop();
}
TEST(HeartbeatCancelReapTest, cancelWhileFlushMutexBusyNotifiesWithoutBlocking) {
    auto manager = std::make_shared<HeartbeatServerManager>();
    auto queue = std::make_shared<HeartbeatServerStreamQueue>(1);
    ASSERT_TRUE(queue->init());
    auto value = stream(manager); queue->addStream(value); value->setOwnerQueue(queue);
    {
        autil::ScopedLock held(value->_flushMutex);
        cancel(value);
        ASSERT_TRUE(value->cancelled());
        ASSERT_TRUE(waitEmpty(queue));
    }
    queue->stop();
    auto delayed = stream(manager); delayed->setOwnerQueue(queue);
    std::weak_ptr<HeartbeatServerStreamQueue> weak = queue; queue.reset();
    ASSERT_TRUE(weak.expired());
    cancel(delayed);
}
}
