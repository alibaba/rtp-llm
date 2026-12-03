#include "navi/engine/TaskQueue.h"
#include "navi/config/NaviConfig.h"
#include "unittest/unittest.h"
#include <atomic>
#include <chrono>
#include <mutex>
#include <unistd.h>
#include <vector>
#include <cstdio>

namespace navi {
struct HeldSessions {
    explicit HeldSessions(size_t n) : tokens(n) {}
    std::vector<TaskQueueHolder> tokens;
    std::mutex lock;
    std::atomic<size_t> started{0};
    void release(size_t i) {
        TaskQueueHolder token;
        { std::lock_guard<std::mutex> guard(lock); token = std::move(tokens[i]); }
        token.release();
    }
};
class HeldSessionItem final : public TaskQueueScheduleItemBase {
public:
    HeldSessionItem(HeldSessions &held, size_t index) : held(held), index(index) {}
    void process() override {
        { std::lock_guard<std::mutex> guard(held.lock); held.tokens[index] = stealTaskQueueHolder(); }
        held.started.fetch_add(1);
    }
    void destroy() override { delete this; }
private:
    HeldSessions &held;
    size_t index;
};
static bool awaitStarted(const HeldSessions &held, size_t count) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (held.started.load() < count && std::chrono::steady_clock::now() < until) {
        usleep(1000);
    }
    return held.started.load() == count;
}
class QueueCleanup {
public:
    QueueCleanup(TaskQueue &queue, HeldSessions &held) : queue(queue), held(held) {}
    ~QueueCleanup() {
        for (size_t pass = 0; pass < 10000 &&
             (queue.getProcessingCount() || queue.getStat().queueCount); ++pass) {
            for (size_t i = 0; i < held.tokens.size(); ++i) { held.release(i); }
            usleep(1000);
        }
        queue.stop();
    }
    TaskQueue &queue;
    HeldSessions &held;
};
TEST(SessionQueueCapacityProbe, real1024CapHoldsWholeSessionToken) {
    TaskQueue queue;
    HeldSessions held(1500);
    ConcurrencyConfig config;
    config.threadNum = 4; config.processingSize = 1024; config.queueSize = 1024;
    ASSERT_TRUE(queue.init("queue_capacity_probe", config, TM_NONE));
    QueueCleanup cleanup(queue, held);
    for (size_t i = 0; i < 1500; ++i) { ASSERT_TRUE(queue.push(i + 1, new HeldSessionItem(held, i))); }
    ASSERT_TRUE(awaitStarted(held, 1024));
    usleep(20000);
    ASSERT_EQ(1024, queue.getProcessingCount());
    ASSERT_EQ(476, queue.getStat().queueCount);
    ASSERT_EQ(1024, held.started.load());
    held.release(0);
    ASSERT_TRUE(awaitStarted(held, 1025));
    ASSERT_EQ(1024, queue.getProcessingCount());
    ASSERT_EQ(475, queue.getStat().queueCount);
    std::printf("QUEUE_CAP_EVIDENCE processing=1024 started=1024 queued=476; release_one_started=1025 queued_after=475\n");
}
TEST(SessionQueueCapacityProbe, real8192Allows1500DistinctHeldItems) {
    TaskQueue queue;
    HeldSessions held(1500);
    ConcurrencyConfig config;
    config.threadNum = 4; config.processingSize = 8192; config.queueSize = 8192;
    ASSERT_TRUE(queue.init("queue_capacity_fixed_probe", config, TM_NONE));
    QueueCleanup cleanup(queue, held);
    for (size_t i = 0; i < 1500; ++i) { ASSERT_TRUE(queue.push(i + 1, new HeldSessionItem(held, i))); }
    ASSERT_TRUE(awaitStarted(held, 1500));
    ASSERT_EQ(1500, queue.getProcessingCount());
    ASSERT_EQ(0, queue.getStat().queueCount);
    std::printf("QUEUE_CAP_FIXED_EVIDENCE processing=8192 started=1500 queued=0; distinct_held_items=1500\n");
}
}
