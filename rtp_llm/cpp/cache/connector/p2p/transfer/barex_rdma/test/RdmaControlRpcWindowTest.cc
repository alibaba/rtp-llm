#include "rtp_llm/cpp/cache/connector/p2p/transfer/barex_rdma/RdmaControlRpcWindow.h"

#include <atomic>
#include <future>
#include <gtest/gtest.h>

namespace rtp_llm::transfer::barex_rdma {
namespace {
using namespace std::chrono_literals;
using Clock = RdmaControlRpcWindow::Clock;
using Status = RdmaControlRpcWindow::Status;

TEST(RdmaControlRpcWindowTest, LimitIsPerEndpointAndHonorsDeadline) {
    RdmaControlRpcWindow window(1);
    auto held = window.acquire("127.0.0.1", 9000, Clock::now() + 1s, {});
    ASSERT_TRUE(held.permit);
    EXPECT_EQ(held.status, Status::ACQUIRED);
    auto other_port = window.acquire("127.0.0.1", 9001, Clock::now() + 1s, {});
    auto other_ip = window.acquire("127.0.0.2", 9000, Clock::now() + 1s, {});
    EXPECT_TRUE(other_port.permit);
    EXPECT_TRUE(other_ip.permit);

    auto expired = window.acquire("127.0.0.1", 9000, Clock::now() + 10ms, {});
    EXPECT_EQ(expired.status, Status::EXPIRED);
    EXPECT_FALSE(expired.permit);

    held.permit.reset();
    EXPECT_TRUE(window.acquire("127.0.0.1", 9000, Clock::now() + 1s, {}).permit);
}

TEST(RdmaControlRpcWindowTest, CallbackCanReturnPermitBeforeItsOwnerIsDestroyed) {
    RdmaControlRpcWindow window(1);
    auto held = window.acquire("127.0.0.1", 9000, Clock::now() + 1s, {});
    ASSERT_TRUE(held.permit);

    auto wait = std::async(std::launch::async, [&] {
        return window.acquire("127.0.0.1", 9000, Clock::now() + 1s, {});
    });
    EXPECT_EQ(wait.wait_for(10ms), std::future_status::timeout);
    held.permit->release();
    held.permit->release();
    ASSERT_EQ(wait.wait_for(1s), std::future_status::ready);
    auto next = wait.get();
    ASSERT_TRUE(next.permit);
    held.permit.reset();
    EXPECT_EQ(window.acquire("127.0.0.1", 9000, Clock::now() + 10ms, {}).status, Status::EXPIRED);
}

TEST(RdmaControlRpcWindowTest, CancelledWaiterDoesNotConsumeOrReturnAnotherCallsPermit) {
    RdmaControlRpcWindow window(1);
    auto held = window.acquire("127.0.0.1", 9000, Clock::now() + 1s, {});
    ASSERT_TRUE(held.permit);
    std::atomic<bool> cancelled{false};
    auto wait = std::async(std::launch::async, [&] {
        return window.acquire("127.0.0.1", 9000, Clock::now() + 1s, [&] { return cancelled.load(); });
    });
    EXPECT_EQ(wait.wait_for(10ms), std::future_status::timeout);
    cancelled.store(true);
    ASSERT_EQ(wait.wait_for(1s), std::future_status::ready);
    auto result = wait.get();
    EXPECT_EQ(result.status, Status::CANCELLED);
    EXPECT_FALSE(result.permit);
    EXPECT_EQ(window.acquire("127.0.0.1", 9000, Clock::now() + 10ms, {}).status, Status::EXPIRED);
}
}  // namespace
}  // namespace rtp_llm::transfer::barex_rdma
