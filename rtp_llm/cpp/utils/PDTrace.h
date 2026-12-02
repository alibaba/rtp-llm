// Copyright (c) 2026 Alibaba Cloud.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace rtp_llm {

enum class PDTraceEvent {
    PROCESS_IDENTITY,
    PREFILL_ROUTE,
    PREFILL_ENQUEUE_CONTROL,
    PREFILL_GENERATE_CONTROL,
    DECODE_ALLOCATE_CONTROL,
    DECODE_INSTALL_CONTROL,
    HIXL_PLAN_CONTROL,
    PREFILL_ENQUEUE,
    PREFILL_OUTPUT_READY,
    PREFILL_CACHE,
    PREFILL_GENERATE_SEND,
    DECODE_ALLOCATED,
    DECODE_LOAD_BEGIN,
    DECODE_LOAD_END,
    DECODE_GENERATE_RECEIVED,
    DECODE_READY,
    DECODE_CACHE,
    SCHEDULER_LOCK,
    SCHEDULER_CYCLE,
    SCHEDULER_ADMIT,
    ENGINE_DISPATCH,
    HIXL_LOAD_QUEUED,
    HIXL_MANIFEST_BEGIN,
    HIXL_MANIFEST_READY,
    HIXL_READ_BEGIN,
    HIXL_READ_END,
    HIXL_LOAD_END,
};

// Opt-in host observations. No device synchronization or inference state is changed.
// Each process writes <RTP_LLM_PD_TRACE_FILE_PREFIX>.<pid>.csv on a background thread.
// Queue overflow/key overflow and I/O errors invalidate measurement, never inference.
class PDTrace {
public:
    static PDTrace& instance();
    static uint64_t nowNs();  // CLOCK_MONOTONIC; comparable only on the same host/boot.

    explicit PDTrace(const char* file_prefix, size_t capacity = 16384);
    ~PDTrace();
    PDTrace(const PDTrace&)            = delete;
    PDTrace& operator=(const PDTrace&) = delete;

    bool     enabled() const;
    uint64_t nextSpan();
    void     record(PDTraceEvent     event,
                    int64_t          request_id,
                    uint64_t         span_id  = 0,
                    uint64_t         start_ns = 0,
                    int64_t          value1   = 0,
                    int64_t          value2   = 0,
                    std::string_view key      = {});

private:
    struct Record {
        PDTraceEvent event;
        uint64_t     timestamp_ns;
        int64_t      request_id;
        uint64_t     span_id;
        uint64_t     start_ns;
        int64_t      value1;
        int64_t      value2;
        char         key[160];
    };
    void writeLoop();
    bool writeBatch(const std::vector<Record>& batch, uint64_t written, bool final);

    const size_t            capacity_;
    FILE*                   file_{nullptr};
    std::atomic<bool>       enabled_{false};
    std::atomic<uint64_t>   sequence_{0};
    std::atomic<uint64_t>   dropped_{0};
    std::mutex              mutex_;
    std::condition_variable changed_;
    std::vector<Record>     pending_;
    bool                    stopping_{false};
    std::thread             writer_;
};

// Scope timers include lock/control waits; idle/network waits are only excluded
// by where the scope is placed, never by subtracting measured percentiles.
class PDTraceScope {
public:
    PDTraceScope(PDTraceEvent event, int64_t request_id, uint64_t span_id = 0):
        trace_(PDTrace::instance()),
        event_(event),
        request_id_(request_id),
        span_id_(span_id),
        start_ns_(trace_.enabled() ? PDTrace::nowNs() : 0) {}
    ~PDTraceScope() {
        if (start_ns_) {
            trace_.record(event_, request_id_, span_id_, start_ns_);
        }
    }
    PDTraceScope(const PDTraceScope&)            = delete;
    PDTraceScope& operator=(const PDTraceScope&) = delete;

private:
    PDTrace&           trace_;
    const PDTraceEvent event_;
    const int64_t      request_id_;
    const uint64_t     span_id_;
    const uint64_t     start_ns_;
};

}  // namespace rtp_llm
