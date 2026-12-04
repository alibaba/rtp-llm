#include "gtest/gtest.h"
#include "rtp_llm/cpp/config/StaticConfig.h"
#include <future>
#define private public
#include "rtp_llm/models_py/bindings/core/CacheStoreAsyncWriter.h"

#include <atomic>
#include <thread>
#include <vector>

namespace rtp_llm {

class CacheStoreAsyncWriterTest: public ::testing::Test {
protected:
    void SetUp() override {
        original_core_dump_                          = StaticConfig::user_ft_core_dump_on_exception;
        StaticConfig::user_ft_core_dump_on_exception = false;
    }
    void TearDown() override {
        StaticConfig::user_ft_core_dump_on_exception = original_core_dump_;
    }
    bool original_core_dump_;
};

TEST_F(CacheStoreAsyncWriterTest, DefersThreadPoolUntilInit) {
    CacheStoreAsyncWriter writer;
    ASSERT_EQ(nullptr, writer.thread_pool_);

    writer.init();
    ASSERT_NE(nullptr, writer.thread_pool_);
    writer.waitAllDone();
}

TEST_F(CacheStoreAsyncWriterTest, InitAndWaitBasic) {
    CacheStoreAsyncWriter writer;
    ASSERT_TRUE(writer.state_ == CacheStoreAsyncWriter::State::IDLE);

    writer.init();
    ASSERT_FALSE(writer.state_ == CacheStoreAsyncWriter::State::IDLE);

    std::atomic<int> counter{0};
    writer.submit([&counter]() { counter.fetch_add(1); });
    writer.submit([&counter]() { counter.fetch_add(1); });
    writer.submit([&counter]() { counter.fetch_add(1); });

    writer.waitAllDone();
    ASSERT_TRUE(writer.state_ == CacheStoreAsyncWriter::State::IDLE);
    ASSERT_EQ(3, counter.load());
}

TEST_F(CacheStoreAsyncWriterTest, WaitAllDoneWhileIdleThrows) {
    CacheStoreAsyncWriter writer;
    ASSERT_ANY_THROW(writer.waitAllDone());
}

TEST_F(CacheStoreAsyncWriterTest, SubmitWhileIdleThrows) {
    CacheStoreAsyncWriter writer;
    ASSERT_ANY_THROW(writer.submit([]() {}));
}

TEST_F(CacheStoreAsyncWriterTest, InitWhileRunningThrows) {
    CacheStoreAsyncWriter writer;
    writer.init();

    ASSERT_ANY_THROW(writer.init());

    // Writer should still be functional after the failed second init.
    std::atomic<int> counter{0};
    writer.submit([&counter]() { counter.fetch_add(1); });
    writer.waitAllDone();
    ASSERT_EQ(1, counter.load());
}

TEST_F(CacheStoreAsyncWriterTest, InitWaitCycle) {
    CacheStoreAsyncWriter writer;
    std::vector<int>      order;

    writer.init();
    writer.submit([&]() { order.push_back(1); });
    writer.submit([&]() { order.push_back(2); });
    writer.waitAllDone();

    ASSERT_EQ(2u, order.size());

    writer.init();
    writer.submit([&]() { order.push_back(3); });
    writer.waitAllDone();

    ASSERT_EQ(3u, order.size());
    ASSERT_EQ(3, order.back());
}

TEST_F(CacheStoreAsyncWriterTest, AsyncExecution) {
    CacheStoreAsyncWriter writer;
    writer.init();

    auto              main_tid = std::this_thread::get_id();
    std::atomic<bool> different_thread{false};

    writer.submit([&]() {
        if (std::this_thread::get_id() != main_tid) {
            different_thread.store(true);
        }
    });
    writer.waitAllDone();

    ASSERT_TRUE(different_thread.load());
}

TEST_F(CacheStoreAsyncWriterTest, ExceptionPropagation) {
    CacheStoreAsyncWriter writer;
    writer.init();

    writer.submit([]() { throw std::runtime_error("test error"); });

    ASSERT_THROW(writer.waitAllDone(), std::runtime_error);

    // After exception, writer should be back in IDLE and re-initializable.
    ASSERT_TRUE(writer.state_ == CacheStoreAsyncWriter::State::IDLE);
    writer.init();
    std::atomic<int> counter{0};
    writer.submit([&counter]() { counter.fetch_add(1); });
    writer.waitAllDone();
    ASSERT_EQ(1, counter.load());
}

TEST_F(CacheStoreAsyncWriterTest, FirstExceptionKeptOnMultipleFailures) {
    CacheStoreAsyncWriter writer;
    writer.init();

    writer.submit([]() { throw std::runtime_error("first"); });
    writer.submit([]() { throw std::runtime_error("second"); });

    try {
        writer.waitAllDone();
        FAIL() << "expected exception";
    } catch (const std::runtime_error& e) {
        std::string msg = e.what();
        ASSERT_TRUE(msg == "first" || msg == "second") << "unexpected: " << msg;
    }
}

TEST_F(CacheStoreAsyncWriterTest, WaitWithoutSubmit) {
    CacheStoreAsyncWriter writer;
    writer.init();
    writer.waitAllDone();
    ASSERT_TRUE(writer.state_ == CacheStoreAsyncWriter::State::IDLE);
}

TEST_F(CacheStoreAsyncWriterTest, ManyCycles) {
    CacheStoreAsyncWriter writer;
    std::atomic<int>      total{0};

    for (int cycle = 0; cycle < 50; ++cycle) {
        writer.init();
        for (int i = 0; i < 5; ++i) {
            writer.submit([&total]() { total.fetch_add(1); });
        }
        writer.waitAllDone();
    }
    ASSERT_EQ(250, total.load());
}

TEST_F(CacheStoreAsyncWriterTest, DoubleWaitAllDoneThrows) {
    CacheStoreAsyncWriter writer;
    writer.init();
    writer.waitAllDone();
    ASSERT_ANY_THROW(writer.waitAllDone());
}

TEST_F(CacheStoreAsyncWriterTest, PostProcessingPrecedesDrain) {
    CacheStoreAsyncWriter writer;
    writer.init();
    std::atomic<bool> post_submitted{false};
    std::atomic<bool> worker_done{false};
    writer.submit([&]() {
        while (!post_submitted.load()) {
            std::this_thread::yield();
        }
        worker_done.store(true);
    });
    auto value = writer.completeAfter([&]() {
        post_submitted.store(true);
        return 42;
    });
    EXPECT_EQ(value, 42);
    EXPECT_TRUE(worker_done.load());
    writer.init();
    writer.waitAllDone();
}

TEST_F(CacheStoreAsyncWriterTest, PostProcessingExceptionDrainsAndPreservesPrimaryError) {
    CacheStoreAsyncWriter writer;
    writer.init();
    std::atomic<bool> done{false};
    writer.submit([&]() {
        done.store(true);
        throw std::runtime_error("worker");
    });
    try {
        writer.completeAfter([]() -> int { throw std::runtime_error("post"); });
        FAIL() << "expected exception";
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "post");
    }
    EXPECT_TRUE(done.load());
    writer.init();
    writer.waitAllDone();
}

TEST_F(CacheStoreAsyncWriterTest, PostProcessingPropagatesBackgroundFailure) {
    CacheStoreAsyncWriter writer;
    writer.init();
    writer.submit([]() { throw std::runtime_error("worker"); });
    try {
        writer.completeAfter([]() { return 7; });
        FAIL() << "expected exception";
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "worker");
    }
    writer.init();
    writer.waitAllDone();
}

TEST_F(CacheStoreAsyncWriterTest, TrackedPublicationRequiresExplicitDrainBeforeReuse) {
    CacheStoreAsyncWriter writer;
    writer.init(true);
    auto complete = writer.registerStoreCompletion();
    ASSERT_TRUE(static_cast<bool>(complete));
    writer.waitAllDone();
    EXPECT_ANY_THROW(writer.init());
    complete(nullptr);
    // Duplicate transport callbacks must not underflow the counter.
    complete(nullptr);
    writer.waitStoreCompletions();
    writer.init();
    EXPECT_FALSE(static_cast<bool>(writer.registerStoreCompletion()));
    writer.waitAllDone();
}

TEST_F(CacheStoreAsyncWriterTest, PublicationWaitsForStoreCallbackAfterWorkersFinish) {
    CacheStoreAsyncWriter writer;
    writer.init(true);
    CacheStoreAsyncWriter::StoreCompletionCallback complete;
    writer.submit([&]() { complete = writer.registerStoreCompletion(); });
    writer.waitAllDone();
    ASSERT_TRUE(static_cast<bool>(complete));
    std::promise<void> started;
    auto               ready  = started.get_future();
    auto               waiter = std::async(std::launch::async, [&]() {
        started.set_value();
        writer.waitStoreCompletions();
    });
    ready.wait();
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
    complete(nullptr);
    EXPECT_NO_THROW(waiter.get());
}

TEST_F(CacheStoreAsyncWriterTest, PublicationErrorIsPropagatedAndCycleCanRestart) {
    CacheStoreAsyncWriter writer;
    writer.init(true);
    auto complete = writer.registerStoreCompletion();
    writer.waitAllDone();
    complete(std::make_exception_ptr(std::runtime_error("transport failed")));
    try {
        writer.waitStoreCompletions();
        FAIL() << "expected publication exception";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "transport failed");
    }
    writer.init(true);
    writer.waitAllDone();
    EXPECT_NO_THROW(writer.waitStoreCompletions());
}

TEST_F(CacheStoreAsyncWriterTest, StoreCallbackStateOutlivesWriter) {
    CacheStoreAsyncWriter::StoreCompletionCallback complete;
    {
        CacheStoreAsyncWriter writer;
        writer.init(true);
        complete = writer.registerStoreCompletion();
        writer.waitAllDone();
    }
    EXPECT_NO_THROW(complete(nullptr));
    EXPECT_NO_THROW(complete(nullptr));
}

TEST_F(CacheStoreAsyncWriterTest, PublicationWaitBeforeWorkerDrainIsRejected) {
    CacheStoreAsyncWriter writer;
    writer.init(true);
    EXPECT_ANY_THROW(writer.waitStoreCompletions());
    writer.waitAllDone();
    writer.waitStoreCompletions();
}

}  // namespace rtp_llm
