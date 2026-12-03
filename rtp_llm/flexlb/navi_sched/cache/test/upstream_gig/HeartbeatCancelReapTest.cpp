#include "aios/network/gig/multi_call/new_heartbeat/HeartbeatServerManager.h"
#include "aios/network/gig/multi_call/new_heartbeat/HeartbeatServerStream.h"
#include "aios/network/gig/multi_call/new_heartbeat/HeartbeatServerStreamQueue.h"
#include "unittest/unittest.h"
#include <atomic>
#include <chrono>
#include <thread>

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
    auto run = [&] {
        for (size_t i=0;i<128;++i) {
            auto value = stream(manager);
            queue->addStream(value); value->setOwnerQueue(queue); cancel(value); cancel(value);
        }
    };
    std::thread first(run), second(run); first.join(); second.join();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (queue->getStreamMap()->size()!=1 && std::chrono::steady_clock::now()<deadline) { std::this_thread::yield(); }
    ASSERT_EQ(1u,queue->getStreamMap()->size());
    ASSERT_TRUE(queue->getStreamMap()->count(active->getClientId()));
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
