#include "rtp_llm/cpp/cache/connector/p2p/transfer/barex_rdma/RdmaControlRpcWindow.h"

#include <atomic>
#include <future>
#include <stdexcept>
#include <gtest/gtest.h>

namespace rtp_llm::transfer::barex_rdma {
namespace {
using namespace std::chrono_literals;
using Clock = RdmaControlRpcWindow::Clock;
using Permit = RdmaControlRpcWindow::Permit;
using Status = RdmaControlRpcWindow::Status;

struct Result {
    Status                status;
    std::optional<Permit> permit;
};

std::future<Result> submit(RdmaControlRpcWindow& window,
                           const std::string& ip,
                           uint32_t port,
                           std::chrono::milliseconds timeout,
                           std::function<bool()> is_cancelled = {}) {
    auto promise = std::make_shared<std::promise<Result>>();
    auto result = promise->get_future();
    window.submit(ip, port, Clock::now() + timeout, std::move(is_cancelled),
                  [promise](Status status, std::optional<Permit> permit) {
                      promise->set_value({status, std::move(permit)});
                  });
    return result;
}

TEST(RdmaControlRpcWindowTest, SaturatedEndpointDoesNotBlockOtherEndpoints) {
    RdmaControlRpcWindow window(1, 4);
    auto held = submit(window, "127.0.0.1", 9000, 1s).get();
    ASSERT_TRUE(held.permit);

    auto waiting = submit(window, "127.0.0.1", 9000, 1s);
    EXPECT_EQ(waiting.wait_for(10ms), std::future_status::timeout);
    EXPECT_TRUE(submit(window, "127.0.0.1", 9001, 1s).get().permit);
    EXPECT_TRUE(submit(window, "127.0.0.2", 9000, 1s).get().permit);

    held.permit->release();
    held.permit->release();
    ASSERT_EQ(waiting.wait_for(1s), std::future_status::ready);
    auto next = waiting.get();
    ASSERT_TRUE(next.permit);
    held.permit.reset();
    auto expired = submit(window, "127.0.0.1", 9000, 10ms).get();
    EXPECT_EQ(expired.status, Status::EXPIRED);
    EXPECT_FALSE(expired.permit);
}

TEST(RdmaControlRpcWindowTest, CancellationAndDeadlineAreCheckedBehindFifoHead) {
    std::atomic<bool> cancelled{false};
    RdmaControlRpcWindow window(1, 4);
    auto held = submit(window, "127.0.0.1", 9000, 1s).get();
    ASSERT_TRUE(held.permit);
    auto head = submit(window, "127.0.0.1", 9000, 1s);
    auto cancelled_request = submit(window, "127.0.0.1", 9000, 1s, [&] { return cancelled.load(); });
    auto expiring_request = submit(window, "127.0.0.1", 9000, 30ms);
    ASSERT_EQ(cancelled_request.wait_for(10ms), std::future_status::timeout);
    cancelled.store(true);
    ASSERT_EQ(cancelled_request.wait_for(1s), std::future_status::ready);
    auto result = cancelled_request.get();
    EXPECT_EQ(result.status, Status::CANCELLED);
    EXPECT_FALSE(result.permit);
    EXPECT_EQ(expiring_request.get().status, Status::EXPIRED);
    EXPECT_EQ(head.wait_for(0ms), std::future_status::timeout);
    held.permit.reset();
    EXPECT_TRUE(head.get().permit);
}

TEST(RdmaControlRpcWindowTest, LimitsQueuedWorkAndCompletesItOnStop) {
    auto window = std::make_unique<RdmaControlRpcWindow>(1, 1);
    auto held = submit(*window, "127.0.0.1", 9000, 1s).get();
    ASSERT_TRUE(held.permit);
    auto waiting = submit(*window, "127.0.0.1", 9000, 1s);
    EXPECT_EQ(submit(*window, "127.0.0.1", 9000, 1s).get().status, Status::QUEUE_FULL);
    window->stop();
    EXPECT_EQ(waiting.get().status, Status::STOPPED);
    EXPECT_EQ(submit(*window, "127.0.0.1", 9000, 1s).get().status, Status::STOPPED);
    window.reset();
    // ARPC may return a permit after the sender has stopped.
    held.permit.reset();
}
TEST(RdmaControlRpcWindowTest, ThrowingDeferredCancellationCheckFailsThatRequest) {
    std::atomic<bool> throw_on_check{false};
    RdmaControlRpcWindow window(1, 4);
    auto held = submit(window, "127.0.0.1", 9000, 1s).get();
    ASSERT_TRUE(held.permit);

    auto failing = submit(window, "127.0.0.1", 9000, 1s, [&] {
        if (throw_on_check.load()) {
            throw std::runtime_error("injected cancellation-check exception");
        }
        return false;
    });
    auto next = submit(window, "127.0.0.1", 9000, 1s);
    throw_on_check.store(true);
    ASSERT_EQ(failing.wait_for(1s), std::future_status::ready);
    auto failure = failing.get();
    EXPECT_EQ(failure.status, Status::CANCEL_CHECK_FAILED);
    EXPECT_FALSE(failure.permit);

    held.permit.reset();
    ASSERT_EQ(next.wait_for(1s), std::future_status::ready);
    EXPECT_TRUE(next.get().permit);
}

TEST(RdmaControlRpcWindowTest, ThrowingDeferredCallbackReturnsPermitAndDispatchContinues) {
    std::atomic<int> calls{0};
    RdmaControlRpcWindow window(1, 4);
    auto held = submit(window, "127.0.0.1", 9000, 1s).get();
    ASSERT_TRUE(held.permit);

    window.submit("127.0.0.1", 9000, Clock::now() + 1s, {},
                  [&](Status status, std::optional<Permit> permit) {
                      EXPECT_EQ(status, Status::ACQUIRED);
                      EXPECT_TRUE(permit);
                      ++calls;
                      throw std::runtime_error("injected callback exception");
                  });
    auto next = submit(window, "127.0.0.1", 9000, 1s);
    held.permit.reset();
    ASSERT_EQ(next.wait_for(1s), std::future_status::ready);
    EXPECT_TRUE(next.get().permit);
    EXPECT_EQ(calls.load(), 1);
}
}  // namespace
}  // namespace rtp_llm::transfer::barex_rdma
