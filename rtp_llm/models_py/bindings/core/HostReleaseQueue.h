#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include <torch/extension.h>

#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

// Drains released host tensor rounds on a dedicated thread. Destroying a pinned
// tensor calls into the CUDA driver host allocator, which records an event and
// can block for an unbounded time while other threads hold driver locks; doing
// that inline on the forward path stalls the whole DP/EP collective.
class HostReleaseQueue {
public:
    static constexpr size_t               kBacklogWarnDepth = 8;
    static constexpr std::chrono::seconds kWarnInterval{10};

    HostReleaseQueue()                                   = default;
    HostReleaseQueue(const HostReleaseQueue&)            = delete;
    HostReleaseQueue& operator=(const HostReleaseQueue&) = delete;

    ~HostReleaseQueue() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    void submit(std::vector<torch::Tensor> tensors) {
        if (tensors.empty()) {
            return;
        }
        bool warn = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.push_back(std::move(tensors));
            const auto now = std::chrono::steady_clock::now();
            if (queue_.size() > kBacklogWarnDepth && now - last_warn_ >= kWarnInterval) {
                last_warn_ = now;
                warn       = true;
            }
            if (!worker_.joinable()) {
                worker_ = std::thread([this] { run(); });
            }
        }
        if (warn) {
            RTP_LLM_LOG_WARNING("pinned host release backlog depth=%zu, driver allocator may be blocked", pending());
        }
        cv_.notify_one();
    }

    size_t pending() {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

private:
    void run() {
#if defined(__linux__)
        pthread_setname_np(pthread_self(), "host-release");
#endif
        for (;;) {
            std::vector<torch::Tensor> batch;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
                if (queue_.empty()) {
                    return;
                }
                batch = std::move(queue_.front());
                queue_.pop_front();
            }
            batch.clear();
        }
    }

    std::mutex                             mutex_;
    std::condition_variable                cv_;
    std::deque<std::vector<torch::Tensor>> queue_;
    std::thread                            worker_;
    bool                                   stop_ = false;
    std::chrono::steady_clock::time_point  last_warn_{};
};

}  // namespace rtp_llm