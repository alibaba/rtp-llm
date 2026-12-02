// Copyright (c) 2026 Alibaba Cloud.
// SPDX-License-Identifier: Apache-2.0
#include "rtp_llm/cpp/utils/PDTrace.h"
#include <gtest/gtest.h>

#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>

namespace rtp_llm {
namespace {
class PDTraceTest: public ::testing::Test {
protected:
    void SetUp() override {
        static std::atomic<uint64_t> sequence{0};
        prefix =
            ::testing::TempDir() + "pd-trace-" + std::to_string(getpid()) + "-" + std::to_string(sequence.fetch_add(1));
        path = prefix + "." + std::to_string(getpid()) + ".csv";
    }
    void TearDown() override {
        unlink(path.c_str());
    }
    std::string read() const {
        std::ifstream file(path);
        return std::string(std::istreambuf_iterator<char>(file), {});
    }
    std::string prefix;
    std::string path;
};

TEST_F(PDTraceTest, DisabledDoesNotOpenFileOrAllocateSpans) {
    PDTrace trace(nullptr);
    EXPECT_FALSE(trace.enabled());
    EXPECT_EQ(trace.nextSpan(), 0);
    trace.record(PDTraceEvent::ENGINE_DISPATCH, 1);
}

TEST_F(PDTraceTest, ConcurrentProducersAreDrainedWithUniqueSpans) {
    constexpr int workers = 4;
    constexpr int each    = 500;
    const auto    before  = PDTrace::nowNs();
    {
        PDTrace trace(prefix.c_str());
        ASSERT_TRUE(trace.enabled());
        std::vector<std::thread> producers;
        for (int worker = 0; worker < workers; ++worker) {
            producers.emplace_back([&, worker] {
                for (int index = 0; index < each; ++index) {
                    trace.record(PDTraceEvent::ENGINE_DISPATCH, worker * each + index, trace.nextSpan(), before);
                }
            });
        }
        for (auto& producer : producers) {
            producer.join();
        }
    }
    const auto         after = PDTrace::nowNs();
    std::set<uint64_t> spans;
    std::set<int>      requests;
    std::istringstream lines(read());
    std::string        line;
    while (std::getline(lines, line)) {
        if (line.find(",engine_dispatch,") == std::string::npos) {
            continue;
        }
        std::istringstream fields(line);
        std::string        stamp, name, request, span;
        std::getline(fields, stamp, ',');
        std::getline(fields, name, ',');
        std::getline(fields, request, ',');
        std::getline(fields, span, ',');
        EXPECT_GE(std::stoull(stamp), before);
        EXPECT_LE(std::stoull(stamp), after);
        EXPECT_TRUE(spans.insert(std::stoull(span)).second);
        EXPECT_TRUE(requests.insert(std::stoi(request)).second);
    }
    EXPECT_EQ(requests.size(), workers * each);
    EXPECT_NE(read().find(",trace_end,-1,0,0,0,2000,"), std::string::npos);
    EXPECT_NE(read().find("/CLOCK_MONOTONIC"), std::string::npos);
}

TEST_F(PDTraceTest, CsvEscapingAndOversizedKeysAreAuditable) {
    {
        PDTrace trace(prefix.c_str());
        trace.record(PDTraceEvent::HIXL_MANIFEST_READY, 7, 9, 0, 123456, 12, "comma, \"quote\"\nline");
        trace.record(PDTraceEvent::HIXL_MANIFEST_READY, 8, 10, 0, 0, 0, std::string(160, 'x'));
    }
    const auto text = read();
    EXPECT_NE(text.find("\"comma, \"\"quote\"\"\nline\""), std::string::npos);
    EXPECT_NE(text.find(",trace_end,-1,0,0,1,1,"), std::string::npos);
}

TEST_F(PDTraceTest, BoundedQueueAccountsForEveryAcceptedOrDroppedEvent) {
    constexpr uint64_t count = 100000;
    {
        PDTrace trace(prefix.c_str(), 2);
        for (uint64_t index = 0; index < count; ++index) {
            trace.record(PDTraceEvent::ENGINE_DISPATCH, index);
        }
    }
    const auto text = read();
    const auto last = text.rfind(",trace_end,");
    ASSERT_NE(last, std::string::npos);
    std::istringstream fields(text.substr(last));
    std::string        field;
    for (int index = 0; index < 6; ++index) {
        std::getline(fields, field, ',');
    }
    const auto dropped = std::stoull(field);
    std::getline(fields, field, ',');
    const auto written = std::stoull(field);
    EXPECT_GT(dropped, 0);
    EXPECT_EQ(dropped + written, count);
}

TEST_F(PDTraceTest, ExistingOutputIsNeverOverwrittenAndOpenFailureIsVisible) {
    {
        PDTrace first(prefix.c_str());
        ASSERT_TRUE(first.enabled());
        PDTrace second(prefix.c_str());
        EXPECT_FALSE(second.enabled());
        first.record(PDTraceEvent::DECODE_READY, 42);
    }
    EXPECT_NE(read().find(",decode_ready,42,"), std::string::npos);
    PDTrace missing((prefix + "/missing/file").c_str());
    EXPECT_FALSE(missing.enabled());
}
}  // namespace
}  // namespace rtp_llm
