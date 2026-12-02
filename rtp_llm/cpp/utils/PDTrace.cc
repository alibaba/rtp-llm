// Copyright (c) 2026 Alibaba Cloud.
// SPDX-License-Identifier: Apache-2.0
#include "rtp_llm/cpp/utils/PDTrace.h"

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

namespace rtp_llm {
namespace {
const char* eventName(PDTraceEvent event) {
    switch (event) {
#define PD_TRACE_NAME(symbol, label)                                                                                   \
    case PDTraceEvent::symbol:                                                                                         \
        return label
        PD_TRACE_NAME(PROCESS_IDENTITY, "process_identity");
        PD_TRACE_NAME(PREFILL_ROUTE, "prefill_route");
        PD_TRACE_NAME(PREFILL_ENQUEUE_CONTROL, "prefill_enqueue_control");
        PD_TRACE_NAME(PREFILL_GENERATE_CONTROL, "prefill_generate_control");
        PD_TRACE_NAME(DECODE_ALLOCATE_CONTROL, "decode_allocate_control");
        PD_TRACE_NAME(DECODE_INSTALL_CONTROL, "decode_install_control");
        PD_TRACE_NAME(HIXL_PLAN_CONTROL, "hixl_plan_control");
        PD_TRACE_NAME(PREFILL_ENQUEUE, "prefill_enqueue");
        PD_TRACE_NAME(PREFILL_OUTPUT_READY, "prefill_output_ready");
        PD_TRACE_NAME(PREFILL_CACHE, "prefill_cache");
        PD_TRACE_NAME(PREFILL_GENERATE_SEND, "prefill_generate_send");
        PD_TRACE_NAME(DECODE_ALLOCATED, "decode_allocated");
        PD_TRACE_NAME(DECODE_LOAD_BEGIN, "decode_load_begin");
        PD_TRACE_NAME(DECODE_LOAD_END, "decode_load_end");
        PD_TRACE_NAME(DECODE_GENERATE_RECEIVED, "decode_generate_received");
        PD_TRACE_NAME(DECODE_READY, "decode_ready");
        PD_TRACE_NAME(DECODE_CACHE, "decode_cache");
        PD_TRACE_NAME(SCHEDULER_LOCK, "scheduler_lock");
        PD_TRACE_NAME(SCHEDULER_CYCLE, "scheduler_cycle");
        PD_TRACE_NAME(SCHEDULER_ADMIT, "scheduler_admit");
        PD_TRACE_NAME(ENGINE_DISPATCH, "engine_dispatch");
        PD_TRACE_NAME(HIXL_LOAD_QUEUED, "hixl_load_queued");
        PD_TRACE_NAME(HIXL_MANIFEST_BEGIN, "hixl_manifest_begin");
        PD_TRACE_NAME(HIXL_MANIFEST_READY, "hixl_manifest_ready");
        PD_TRACE_NAME(HIXL_READ_BEGIN, "hixl_read_begin");
        PD_TRACE_NAME(HIXL_READ_END, "hixl_read_end");
        PD_TRACE_NAME(HIXL_LOAD_END, "hixl_load_end");
#undef PD_TRACE_NAME
    }
    std::abort();
}

void quoted(std::ostream& out, std::string_view text) {
    out << '"';
    for (char value : text) {
        if (value == '"') {
            out << '"';
        }
        out << value;
    }
    out << '"';
}
}  // namespace

PDTrace& PDTrace::instance() {
    static PDTrace trace(std::getenv("RTP_LLM_PD_TRACE_FILE_PREFIX"));
    return trace;
}

uint64_t PDTrace::nowNs() {
    timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return uint64_t(value.tv_sec) * 1000000000ULL + value.tv_nsec;
}

PDTrace::PDTrace(const char* file_prefix, size_t capacity): capacity_(capacity) {
    if (file_prefix == nullptr || file_prefix[0] == '\0') {
        return;
    }
    const std::string path = std::string(file_prefix) + "." + std::to_string(getpid()) + ".csv";
    file_                  = std::fopen(path.c_str(), "wx");
    if (file_ == nullptr) {
        std::fprintf(stderr, "PD_TRACE_IO_ERROR opening %s: %s\n", path.c_str(), std::strerror(errno));
        return;
    }
    pending_.reserve(capacity_);
    utsname host;
    uname(&host);
    std::string boot;
    std::ifstream("/proc/sys/kernel/random/boot_id") >> boot;
    std::ostringstream header;
    header << "timestamp_ns,event,request_id,span_id,start_ns,value1,value2,key\n";
    header << nowNs() << ",trace_begin,-1,0,0,1," << getpid() << ',';
    quoted(header, std::string(host.nodename) + "/" + boot + "/CLOCK_MONOTONIC");
    header << '\n';
    const auto text = header.str();
    if (std::fwrite(text.data(), 1, text.size(), file_) != text.size() || std::fflush(file_) != 0) {
        std::fprintf(stderr, "PD_TRACE_IO_ERROR writing header: %s\n", std::strerror(errno));
        std::fclose(file_);
        file_ = nullptr;
        return;
    }
    enabled_.store(true, std::memory_order_relaxed);
    writer_ = std::thread([this] { writeLoop(); });
}

PDTrace::~PDTrace() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    changed_.notify_one();
    if (writer_.joinable()) {
        writer_.join();
    }
    if (file_ != nullptr && std::fclose(file_) != 0) {
        std::fprintf(stderr, "PD_TRACE_IO_ERROR closing trace: %s\n", std::strerror(errno));
    }
}

bool PDTrace::enabled() const {
    return enabled_.load(std::memory_order_relaxed);
}

uint64_t PDTrace::nextSpan() {
    return enabled() ? sequence_.fetch_add(1, std::memory_order_relaxed) + 1 : 0;
}

void PDTrace::record(PDTraceEvent     event,
                     int64_t          request_id,
                     uint64_t         span_id,
                     uint64_t         start_ns,
                     int64_t          value1,
                     int64_t          value2,
                     std::string_view key) {
    if (!enabled()) {
        return;
    }
    Record row{event, nowNs(), request_id, span_id, start_ns, value1, value2, {}};
    if (key.size() >= sizeof(row.key)) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!key.empty()) {
        std::memcpy(row.key, key.data(), key.size());
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (pending_.size() == capacity_) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    pending_.push_back(row);
    if (pending_.size() == capacity_ / 2) {
        changed_.notify_one();
    }
}

bool PDTrace::writeBatch(const std::vector<Record>& batch, uint64_t written, bool final) {
    std::ostringstream out;
    for (const auto& row : batch) {
        out << row.timestamp_ns << ',' << eventName(row.event) << ',' << row.request_id << ',' << row.span_id << ','
            << row.start_ns << ',' << row.value1 << ',' << row.value2 << ',';
        quoted(out, row.key);
        out << '\n';
    }
    out << nowNs() << ',' << (final ? "trace_end" : "trace_flush") << ",-1,0,0,"
        << dropped_.load(std::memory_order_relaxed) << ',' << written << ",\"\"\n";
    const auto text = out.str();
    if (std::fwrite(text.data(), 1, text.size(), file_) != text.size() || std::fflush(file_) != 0) {
        enabled_.store(false, std::memory_order_relaxed);
        std::fprintf(stderr, "PD_TRACE_IO_ERROR writing trace: %s\n", std::strerror(errno));
        return false;
    }
    return true;
}

void PDTrace::writeLoop() {
    std::vector<Record> batch;
    batch.reserve(capacity_);
    uint64_t written = 0;
    for (;;) {
        bool final;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait_for(
                lock, std::chrono::milliseconds(100), [this] { return stopping_ || pending_.size() >= capacity_ / 2; });
            batch.swap(pending_);
            final = stopping_;
        }
        written += batch.size();
        if (!writeBatch(batch, written, final) || final) {
            return;
        }
        batch.clear();
    }
}

}  // namespace rtp_llm
