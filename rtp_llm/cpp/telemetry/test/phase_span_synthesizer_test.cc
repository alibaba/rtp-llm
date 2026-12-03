#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "gtest/gtest.h"

#include "opentelemetry/exporters/memory/in_memory_span_data.h"
#include "opentelemetry/exporters/memory/in_memory_span_exporter_factory.h"
#include "opentelemetry/trace/span_context.h"

#include "rtp_llm/cpp/telemetry/PhaseSpanSynthesizer.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"

namespace rtp_llm {
namespace telemetry {

namespace trace_api       = opentelemetry::trace;
namespace memory_exporter = opentelemetry::exporter::memory;
namespace nostd           = opentelemetry::nostd;

namespace {

class PhaseSpanSynthesizerTest: public ::testing::Test {
protected:
    void SetUp() override {
        TelemetryRuntime::shutdown(5000);
        auto            exporter = memory_exporter::InMemorySpanExporterFactory::Create(span_data_);
        TelemetryConfig config;
        config.enabled = true;
        config.role    = "test";
        config.tp_rank = 0;
        ASSERT_TRUE(TelemetryRuntime::initWithExporter(std::move(exporter), config));
    }

    void TearDown() override {
        TelemetryRuntime::shutdown(5000);
    }

    // Creates a parent SERVER span and returns it.
    nostd::shared_ptr<trace_api::Span> createParentSpan(const std::string& name) {
        auto                        tracer = TelemetryRuntime::tracer();
        trace_api::StartSpanOptions options;
        options.kind = trace_api::SpanKind::kServer;
        return tracer->StartSpan(name, options);
    }

    // Finds a span by name in the exported span data.
    const opentelemetry::sdk::trace::SpanData*
    findSpan(const std::vector<std::unique_ptr<opentelemetry::sdk::trace::SpanData>>& spans, const std::string& name) {
        for (const auto& s : spans) {
            if (s->GetName() == name) {
                return s.get();
            }
        }
        return nullptr;
    }

    // Returns the string value of a span attribute, or "" when absent.
    std::string getStringAttribute(const opentelemetry::sdk::trace::SpanData* span, const std::string& key) {
        const auto& attrs = span->GetAttributes();
        auto        it    = attrs.find(key);
        if (it == attrs.end()) {
            return "";
        }
        if (const auto* value = opentelemetry::nostd::get_if<std::string>(&it->second)) {
            return *value;
        }
        return "";
    }

    bool getBoolAttribute(const opentelemetry::sdk::trace::SpanData* span, const std::string& key) {
        const auto& attrs = span->GetAttributes();
        auto        it    = attrs.find(key);
        return it != attrs.end() && opentelemetry::nostd::get<bool>(it->second);
    }

    int64_t getInt64Attribute(const opentelemetry::sdk::trace::SpanData* span, const std::string& key) {
        const auto& attrs = span->GetAttributes();
        auto        it    = attrs.find(key);
        return it == attrs.end() ? -1 : opentelemetry::nostd::get<int64_t>(it->second);
    }

    // Re-initializes the runtime with an explicit engine identity. SetUp() has
    // already started one at world_rank 0, and initWithExporter refuses to run
    // while ACTIVE, so the old runtime must be shut down first.
    void restartWithWorldRank(int64_t world_rank) {
        TelemetryRuntime::shutdown(5000);
        span_data_.reset();
        auto            exporter = memory_exporter::InMemorySpanExporterFactory::Create(span_data_);
        TelemetryConfig config;
        config.enabled    = true;
        config.role       = "test";
        config.tp_rank    = 0;
        config.world_rank = world_rank;
        ASSERT_TRUE(TelemetryRuntime::initWithExporter(std::move(exporter), config));
    }

    std::shared_ptr<memory_exporter::InMemorySpanData> span_data_;
};

PhaseTiming completedTiming(
    int64_t begin, int64_t running, int64_t first_token, int64_t done, int64_t synthesis_end, int64_t request_id = -1) {
    PhaseTiming timing;
    timing.begin_time_us           = begin;
    timing.running_started         = true;
    timing.running_started_time_us = running;
    timing.first_token_committed   = true;
    timing.first_token_time_us     = first_token;
    timing.generation_done         = true;
    timing.generation_done_time_us = done;
    timing.synthesis_end_time_us   = synthesis_end;
    timing.request_id              = request_id;
    return timing;
}

TEST_F(PhaseSpanSynthesizerTest, FusionModeProducesThreeChildSpans) {
    auto parent          = createParentSpan("rtp_llm.generate_stream_call");
    auto parent_span_id  = parent->GetContext().span_id();
    auto parent_trace_id = parent->GetContext().trace_id();

    auto timing = completedTiming(1000000, 1005000, 1020000, 1100000, 1105000, 42);

    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, /*request_ok=*/true);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();

    // 1 parent + 3 children = 4 spans
    ASSERT_EQ(spans.size(), 4u);

    // Verify wait span
    auto* wait = findSpan(spans, "wait");
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->GetSpanKind(), trace_api::SpanKind::kInternal);
    EXPECT_EQ(wait->GetParentSpanId(), parent_span_id);
    EXPECT_EQ(wait->GetTraceId(), parent_trace_id);
    // start = begin_time = 1000000us = 1s epoch
    auto wait_start_ns = wait->GetStartTime().time_since_epoch().count();
    EXPECT_EQ(wait_start_ns, int64_t(1000000) * 1000);  // µs -> ns
    // duration = 5000us = 5ms
    EXPECT_EQ(wait->GetDuration().count(), int64_t(5000) * 1000);  // µs -> ns
    // Bailian index key: string request_id on every synthesized child span
    EXPECT_EQ(getStringAttribute(wait, "request_id"), "42");
    EXPECT_EQ(wait->GetAttributes().count("rtp_llm.request_id"), 0u);
    // Completed phases carry explicit OK rather than Unset.
    EXPECT_EQ(wait->GetStatus(), trace_api::StatusCode::kOk);

    // Verify prefill span
    auto* prefill = findSpan(spans, "prefill");
    ASSERT_NE(prefill, nullptr);
    EXPECT_EQ(prefill->GetParentSpanId(), parent_span_id);
    // start = begin + wait = 1005000us
    auto prefill_start_ns = prefill->GetStartTime().time_since_epoch().count();
    EXPECT_EQ(prefill_start_ns, int64_t(1005000) * 1000);
    // duration = ttft - wait = 20000 - 5000 = 15000us
    EXPECT_EQ(prefill->GetDuration().count(), int64_t(15000) * 1000);
    EXPECT_EQ(getStringAttribute(prefill, "request_id"), "42");
    EXPECT_EQ(prefill->GetAttributes().count("rtp_llm.request_id"), 0u);
    EXPECT_EQ(prefill->GetStatus(), trace_api::StatusCode::kOk);

    // Verify decode span
    auto* decode = findSpan(spans, "decode");
    ASSERT_NE(decode, nullptr);
    EXPECT_EQ(decode->GetParentSpanId(), parent_span_id);
    // start = first_token_time = 1020000us
    auto decode_start_ns = decode->GetStartTime().time_since_epoch().count();
    EXPECT_EQ(decode_start_ns, int64_t(1020000) * 1000);
    // duration = cost - ttft = 100000 - 20000 = 80000us
    EXPECT_EQ(decode->GetDuration().count(), int64_t(80000) * 1000);
    EXPECT_EQ(getStringAttribute(decode, "request_id"), "42");
    EXPECT_EQ(decode->GetAttributes().count("rtp_llm.request_id"), 0u);
    EXPECT_EQ(decode->GetStatus(), trace_api::StatusCode::kOk);
}

TEST_F(PhaseSpanSynthesizerTest, PrefillReportsAdmissionQueueAndExposedCacheWait) {
    auto parent                        = createParentSpan("parent");
    auto timing                        = completedTiming(1000000, 1009000, 1015000, 1016000, 1017000, 42);
    timing.scheduler_enqueue_time_us   = 1000500;
    timing.can_run_time_us             = 1001000;
    timing.prefill_dispatch_time_us    = 1010000;
    timing.prefill_forward_time_us     = 1012000;
    timing.kv_ready_time_us            = 1005000;
    timing.prefill_previous_release_us = 1010000;
    timing.cache_exposed_wait_us       = 1500;

    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 7u);  // Parent, wait/prefill, and four nonzero pre-forward phases.
    for (const char* phase : {"prefill_admission_queue",
                              "prefill_kv_cache_acquire",
                              "prefill_previous_batch_wait",
                              "prefill_final_prepare"}) {
        EXPECT_NE(findSpan(spans, phase), nullptr);
    }
    const auto* cache_span = findSpan(spans, "prefill_kv_cache_acquire");
    ASSERT_NE(cache_span, nullptr);
    EXPECT_EQ(cache_span->GetStartTime().time_since_epoch().count(), int64_t(1001000) * 1000);
    EXPECT_EQ(cache_span->GetDuration().count(), int64_t(4000) * 1000);
    const auto* previous_wait_span = findSpan(spans, "prefill_previous_batch_wait");
    ASSERT_NE(previous_wait_span, nullptr);
    EXPECT_EQ(previous_wait_span->GetStartTime().time_since_epoch().count(), int64_t(1005000) * 1000);
    EXPECT_EQ(previous_wait_span->GetDuration().count(), int64_t(5000) * 1000);
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillAdmissionQueueWaitUs), 500);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillKvCacheAcquireWallUs), 4000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillEarlyBatchPrepareWallUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillPreviousBatchWaitUs), 5000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), 2000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillCacheExposedWaitUs), 1500);
}

TEST_F(PhaseSpanSynthesizerTest, PrefillAsyncPreparationSplitsPreviousBatchWait) {
    auto parent                             = createParentSpan("parent");
    auto timing                             = completedTiming(1000000, 1011000, 1015000, 1016000, 1017000);
    timing.scheduler_enqueue_time_us        = 1000500;
    timing.can_run_time_us                  = 1001000;
    timing.kv_ready_time_us                 = 1005000;
    timing.prefill_early_prepare_done_us    = 1007000;
    timing.prefill_ready_publish_us         = 1005500;
    timing.prefill_candidate_join_us        = 1007000;
    timing.prefill_previous_release_us      = 1010000;
    timing.prefill_dispatch_time_us         = 1011000;
    timing.prefill_forward_time_us          = 1012000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans           = span_data_->GetSpans();
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillAdmissionQueueWaitUs), 500);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillKvCacheAcquireWallUs), 4000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillEarlyBatchPrepareWallUs), 2000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillPreviousBatchWaitUs), 3000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), 2000);
    auto* early = findSpan(spans, "prefill_early_batch_prepare");
    ASSERT_NE(early, nullptr);
    EXPECT_EQ(early->GetStartTime().time_since_epoch().count(), int64_t(1005000) * 1000);
    EXPECT_EQ(early->GetDuration().count(), int64_t(2000) * 1000);
    auto* previous = findSpan(spans, "prefill_previous_batch_wait");
    ASSERT_NE(previous, nullptr);
    EXPECT_EQ(previous->GetStartTime().time_since_epoch().count(), int64_t(1007000) * 1000);
    EXPECT_EQ(previous->GetDuration().count(), int64_t(3000) * 1000);
    const auto* ready = findSpan(spans, "prefill_ready_to_candidate");
    const auto* claim = findSpan(spans, "prefill_candidate_to_claim");
    const auto* prefill = findSpan(spans, "prefill");
    ASSERT_NE(ready, nullptr);
    ASSERT_NE(claim, nullptr);
    ASSERT_NE(prefill, nullptr);
    EXPECT_EQ(ready->GetDuration().count(), int64_t(1500) * 1000);
    EXPECT_EQ(claim->GetDuration().count(), int64_t(4000) * 1000);
    EXPECT_EQ(prefill->GetStartTime().time_since_epoch().count(), int64_t(1011000) * 1000);
}

TEST_F(PhaseSpanSynthesizerTest, PrefillAsyncPreparationPastReleaseMovesTailToFinalPrepare) {
    auto parent                             = createParentSpan("parent");
    auto timing                             = completedTiming(1000000, 1011000, 1015000, 1016000, 1017000);
    timing.scheduler_enqueue_time_us        = 1000500;
    timing.can_run_time_us                  = 1001000;
    timing.kv_ready_time_us                 = 1005000;
    timing.prefill_previous_release_us      = 1008000;
    timing.prefill_early_prepare_done_us    = 1010000;
    timing.prefill_dispatch_time_us         = 1011000;
    timing.prefill_forward_time_us          = 1012000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans           = span_data_->GetSpans();
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillEarlyBatchPrepareWallUs), 3000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillPreviousBatchWaitUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), 4000);
    EXPECT_EQ(findSpan(spans, "prefill_previous_batch_wait"), nullptr);
}

TEST_F(PhaseSpanSynthesizerTest, InvalidEarlyPrepareMarkerKeepsOtherStagesAndReportsReason) {
    auto parent                             = createParentSpan("parent");
    auto timing                             = completedTiming(1000000, 1011000, 1015000, 1016000, 1017000);
    timing.scheduler_enqueue_time_us        = 1000500;
    timing.can_run_time_us                  = 1001000;
    timing.kv_ready_time_us                 = 1005000;
    timing.prefill_early_prepare_done_us    = 1004000;
    timing.prefill_previous_release_us      = 1010000;
    timing.prefill_dispatch_time_us         = 1011000;
    timing.prefill_forward_time_us          = 1012000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans           = span_data_->GetSpans();
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillKvCacheAcquireWallUs), 4000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillEarlyBatchPrepareWallUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillPreviousBatchWaitUs), 5000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), 2000);
    EXPECT_EQ(getStringAttribute(exported_parent, kAttrRtpLlmPrefillTimingError), "early_prepare_order_invalid");
}

TEST_F(PhaseSpanSynthesizerTest, FailedPrefillReportsInvalidEarlyPrepareMarker) {
    auto parent                          = createParentSpan("parent");
    auto timing                          = completedTiming(1000000, 1011000, 1015000, 1016000, 1017000);
    timing.scheduler_enqueue_time_us     = 1000500;
    timing.can_run_time_us               = 1001000;
    timing.kv_ready_time_us              = 1005000;
    timing.prefill_early_prepare_done_us = 1004000;
    timing.prefill_previous_release_us   = 1010000;
    timing.prefill_dispatch_time_us      = 1011000;
    timing.prefill_forward_time_us       = 1012000;
    timing.error_type                    = "ExecutionFailure";
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, false);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans           = span_data_->GetSpans();
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillKvCacheAcquireWallUs), 4000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillEarlyBatchPrepareWallUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillPreviousBatchWaitUs), 5000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), 2000);
    EXPECT_EQ(getStringAttribute(exported_parent, kAttrRtpLlmPrefillTimingError), "early_prepare_order_invalid");
}

TEST_F(PhaseSpanSynthesizerTest, PrefillWithoutCacheStallReportsZeroExposedWait) {
    auto parent                        = createParentSpan("parent");
    auto timing                        = completedTiming(1000000, 1005000, 1010000, 1011000, 1012000);
    timing.scheduler_enqueue_time_us   = 1001000;
    timing.can_run_time_us             = 1002000;
    timing.prefill_dispatch_time_us    = 1006000;
    timing.prefill_forward_time_us     = 1008000;
    timing.kv_ready_time_us            = 1004000;
    timing.prefill_previous_release_us = 1006000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans           = span_data_->GetSpans();
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillCacheExposedWaitUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillKvCacheAcquireWallUs), 2000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillEarlyBatchPrepareWallUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillPreviousBatchWaitUs), 2000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), 2000);
}

TEST_F(PhaseSpanSynthesizerTest, PrefillNonAsyncPreviousExecutionIsAdmissionQueue) {
    auto parent                        = createParentSpan("parent");
    auto timing                        = completedTiming(1000000, 1009000, 1012000, 1013000, 1014000);
    timing.scheduler_enqueue_time_us   = 1000500;
    timing.prefill_previous_release_us = 1006000;
    timing.can_run_time_us             = 1007000;
    timing.kv_ready_time_us            = 1008000;
    timing.prefill_dispatch_time_us    = 1009000;
    timing.prefill_forward_time_us     = 1010000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans           = span_data_->GetSpans();
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillAdmissionQueueWaitUs), 6500);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillEarlyBatchPrepareWallUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillPreviousBatchWaitUs), 0);
    EXPECT_EQ(findSpan(spans, "prefill_previous_batch_wait"), nullptr);
}

TEST_F(PhaseSpanSynthesizerTest, PrefillLoadTailAfterPreviousBatchHasNoPreviousBatchWait) {
    auto parent                        = createParentSpan("parent");
    auto timing                        = completedTiming(1000000, 1011500, 1015000, 1016000, 1017000);
    timing.scheduler_enqueue_time_us   = 1000500;
    timing.can_run_time_us             = 1001000;
    timing.kv_ready_time_us            = 1011000;
    timing.prefill_previous_release_us = 1008000;
    timing.prefill_dispatch_time_us    = 1012000;
    timing.prefill_forward_time_us     = 1013000;

    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans           = span_data_->GetSpans();
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillKvCacheAcquireWallUs), 10000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillEarlyBatchPrepareWallUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillPreviousBatchWaitUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), 2000);
    EXPECT_EQ(findSpan(spans, "prefill_previous_batch_wait"), nullptr);
}

TEST_F(PhaseSpanSynthesizerTest, MissingKvReadyPreservesAdmissionQueueAndReportsReason) {
    auto parent                      = createParentSpan("parent");
    auto timing                      = completedTiming(1000000, 1009000, 1015000, 1016000, 1017000);
    timing.scheduler_enqueue_time_us = 1000500;
    timing.can_run_time_us           = 1001000;
    timing.prefill_dispatch_time_us  = 1008000;  // Also before RUNNING; KV readiness is the missing phase boundary.
    timing.prefill_forward_time_us   = 1012000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    EXPECT_EQ(spans.size(), 5u);
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillAdmissionQueueWaitUs), 500);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillCacheExposedWaitUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), -1);
    EXPECT_EQ(getStringAttribute(exported_parent, kAttrRtpLlmPrefillTimingError), "kv_ready_order_invalid");
}

TEST_F(PhaseSpanSynthesizerTest, MissingForwardPreservesAdmissionQueueAndReportsReason) {
    auto parent                      = createParentSpan("parent");
    auto timing                      = completedTiming(1000000, 1009000, 1015000, 1016000, 1017000);
    timing.scheduler_enqueue_time_us = 1000500;
    timing.can_run_time_us           = 1001000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    EXPECT_EQ(spans.size(), 4u);
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillAdmissionQueueWaitUs), 500);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), -1);
    EXPECT_EQ(getStringAttribute(exported_parent, kAttrRtpLlmPrefillTimingError), "forward_missing");
}

TEST_F(PhaseSpanSynthesizerTest, SuccessfulPdPrefillWithoutGenerateDoneReportsMissingForward) {
    auto parent                      = createParentSpan("parent");
    auto timing                      = completedTiming(1000000, 1009000, 1015000, 1016000, 1017000);
    timing.generation_done           = false;  // Prefill can hand off to Decode without GenerateDone.
    timing.generation_done_time_us   = 0;
    timing.scheduler_enqueue_time_us = 1000500;
    timing.can_run_time_us           = 1001000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans           = span_data_->GetSpans();
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillAdmissionQueueWaitUs), 500);
    EXPECT_EQ(getStringAttribute(exported_parent, kAttrRtpLlmPrefillTimingError), "forward_missing");
}

TEST_F(PhaseSpanSynthesizerTest, MissingRunningMarkerKeepsCompletePreForwardTimeline) {
    auto parent                        = createParentSpan("parent");
    auto timing                        = completedTiming(1000000, 1009000, 1015000, 1016000, 1017000);
    timing.running_started             = false;
    timing.running_started_time_us     = 0;
    timing.generation_done             = false;
    timing.generation_done_time_us     = 0;
    timing.scheduler_enqueue_time_us   = 1000500;
    timing.can_run_time_us             = 1001000;
    timing.kv_ready_time_us            = 1005000;
    timing.prefill_previous_release_us = 1008000;
    timing.prefill_dispatch_time_us    = 1010000;
    timing.prefill_forward_time_us     = 1012000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans           = span_data_->GetSpans();
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillAdmissionQueueWaitUs), 500);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillKvCacheAcquireWallUs), 4000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillEarlyBatchPrepareWallUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillPreviousBatchWaitUs), 3000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), 4000);
    EXPECT_EQ(getStringAttribute(exported_parent, kAttrRtpLlmPrefillTimingError), "");
}

TEST_F(PhaseSpanSynthesizerTest, LateRunningMarkerDoesNotDiscardPreForwardTimeline) {
    auto parent                        = createParentSpan("parent");
    auto timing                        = completedTiming(1000000, 1009000, 1015000, 1016000, 1017000);
    timing.scheduler_enqueue_time_us   = 1000500;
    timing.can_run_time_us             = 1001000;
    timing.kv_ready_time_us            = 1005000;
    timing.prefill_previous_release_us = 1007000;
    timing.prefill_dispatch_time_us    = 1008000;  // RUNNING is late; the five phase boundaries are valid.
    timing.prefill_forward_time_us     = 1012000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, true);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans           = span_data_->GetSpans();
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillAdmissionQueueWaitUs), 500);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillKvCacheAcquireWallUs), 4000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillEarlyBatchPrepareWallUs), 0);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillPreviousBatchWaitUs), 2000);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), 5000);
    EXPECT_EQ(getStringAttribute(exported_parent, kAttrRtpLlmPrefillTimingError), "dispatch_before_running");
}

TEST_F(PhaseSpanSynthesizerTest, FailedPrefillAfterForwardWithoutRunningDoesNotReportFullWait) {
    auto parent                        = createParentSpan("parent");
    auto timing                        = completedTiming(1000000, 1009000, 1015000, 1016000, 1017000);
    timing.running_started             = false;
    timing.running_started_time_us     = 0;
    timing.scheduler_enqueue_time_us   = 1000500;
    timing.can_run_time_us             = 1001000;
    timing.kv_ready_time_us            = 1005000;
    timing.prefill_previous_release_us = 1008000;
    timing.prefill_dispatch_time_us    = 1010000;
    timing.prefill_forward_time_us     = 1012000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, false);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    EXPECT_EQ(findSpan(spans, "wait"), nullptr);
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), 4000);
}

TEST_F(PhaseSpanSynthesizerTest, CacheLoadFailurePreservesCompletedAdmissionQueue) {
    auto        parent = createParentSpan("parent");
    PhaseTiming timing;
    timing.begin_time_us             = 1000000;
    timing.scheduler_enqueue_time_us = 1000500;
    timing.can_run_time_us           = 1001000;
    timing.synthesis_end_time_us     = 1010000;
    timing.request_id                = 42;
    timing.error_type                = "DependencyFailure";
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, false);
    parent->End();
    ASSERT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    EXPECT_EQ(spans.size(), 3u);  // Parent, completed admission, and truncated wait.
    auto* exported_parent = findSpan(spans, "parent");
    ASSERT_NE(exported_parent, nullptr);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillAdmissionQueueWaitUs), 500);
    EXPECT_EQ(getInt64Attribute(exported_parent, kAttrRtpLlmPrefillFinalPrepareWallUs), -1);
    EXPECT_EQ(getStringAttribute(exported_parent, kAttrRtpLlmPrefillTimingError), "");
    EXPECT_NE(findSpan(spans, "prefill_admission_queue"), nullptr);
}

TEST_F(PhaseSpanSynthesizerTest, NegativeRequestIdSkipsAttribute) {
    auto parent = createParentSpan("parent");

    auto timing = completedTiming(1000000, 1005000, 1020000, 1100000, 1105000);

    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, /*request_ok=*/true);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 4u);

    auto* wait = findSpan(spans, "wait");
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->GetAttributes().count("request_id"), 0u);
    EXPECT_EQ(wait->GetAttributes().count("rtp_llm.request_id"), 0u);
}

TEST_F(PhaseSpanSynthesizerTest, PrefillModeProducesWaitAndPrefillOnly) {
    auto parent         = createParentSpan("rtp_llm.prefill_generate_stream_call");
    auto parent_span_id = parent->GetContext().span_id();

    auto timing = completedTiming(2000000, 2003000, 2050000, 2051000, 2060000);

    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, /*request_ok=*/true);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();

    // 1 parent + 2 children (wait + prefill) = 3 spans
    ASSERT_EQ(spans.size(), 3u);

    auto* wait = findSpan(spans, "wait");
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->GetParentSpanId(), parent_span_id);
    EXPECT_EQ(wait->GetDuration().count(), int64_t(3000) * 1000);

    auto* prefill = findSpan(spans, "prefill");
    ASSERT_NE(prefill, nullptr);
    EXPECT_EQ(prefill->GetParentSpanId(), parent_span_id);
    // duration = ttft - wait = 50000 - 3000 = 47000us
    EXPECT_EQ(prefill->GetDuration().count(), int64_t(47000) * 1000);

    // No decode span
    EXPECT_EQ(findSpan(spans, "decode"), nullptr);
}

TEST_F(PhaseSpanSynthesizerTest, DecodeModeProducesWaitAndDecodeOnly) {
    auto parent         = createParentSpan("rtp_llm.decode_remote_generate");
    auto parent_span_id = parent->GetContext().span_id();

    // The remote first token predates the local Decode begin. Decode ignores
    // that boundary and uses only RUNNING -> GenerateDone.
    auto timing = completedTiming(3000000, 3002000, 2999000, 3200000, 3205000);

    synthesizePhaseSpans(parent, timing, PhaseRole::Decode, /*request_ok=*/true);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();

    // 1 parent + 2 children (wait + decode) = 3 spans
    ASSERT_EQ(spans.size(), 3u);

    auto* wait = findSpan(spans, "wait");
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->GetParentSpanId(), parent_span_id);

    auto* decode = findSpan(spans, "decode");
    ASSERT_NE(decode, nullptr);
    EXPECT_EQ(decode->GetParentSpanId(), parent_span_id);
    // Decode starts at scheduled = begin + wait = 3002000us
    auto decode_start_ns = decode->GetStartTime().time_since_epoch().count();
    EXPECT_EQ(decode_start_ns, int64_t(3002000) * 1000);
    // Decode duration = cost - wait = 200000 - 2000 = 198000us
    EXPECT_EQ(decode->GetDuration().count(), int64_t(198000) * 1000);

    // No prefill span
    EXPECT_EQ(findSpan(spans, "prefill"), nullptr);
}

// Engine identity rides every phase span, sourced from world_rank alone.
// pd_role marks only the compute phases: a fused deployment reports "none"
// rather than omitting the key, and `wait` carries no role at all because
// queueing precedes any producer/consumer distinction.
TEST_F(PhaseSpanSynthesizerTest, FusionPhaseSpansCarryEngineIndexAndNonePdRole) {
    restartWithWorldRank(7);
    auto parent = createParentSpan("parent");
    auto timing = completedTiming(1000000, 1005000, 1020000, 1100000, 1105000, 42);

    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, /*request_ok=*/true);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 4u);

    for (const char* name : {"wait", "prefill", "decode"}) {
        auto* span = findSpan(spans, name);
        ASSERT_NE(span, nullptr) << name;
        EXPECT_EQ(getInt64Attribute(span, "gen_ai.engine.index"), 7) << name;
    }
    auto* fusion_prefill = findSpan(spans, "prefill");
    auto* fusion_decode  = findSpan(spans, "decode");
    auto* fusion_wait    = findSpan(spans, "wait");
    ASSERT_NE(fusion_prefill, nullptr);
    ASSERT_NE(fusion_decode, nullptr);
    ASSERT_NE(fusion_wait, nullptr);
    EXPECT_EQ(getStringAttribute(fusion_prefill, "gen_ai.pd_role"), "none");
    EXPECT_EQ(getStringAttribute(fusion_decode, "gen_ai.pd_role"), "none");
    EXPECT_EQ(fusion_wait->GetAttributes().count("gen_ai.pd_role"), 0u);
}

// Rank 0 is a real rank: omitting the key there would be indistinguishable from
// "this engine reported nothing" on the platform's per-engine view.
TEST_F(PhaseSpanSynthesizerTest, EngineIndexIsWrittenForRankZero) {
    auto parent = createParentSpan("parent");
    auto timing = completedTiming(1000000, 1005000, 1020000, 1100000, 1105000, 42);

    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, /*request_ok=*/true);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans = span_data_->GetSpans();
    auto* wait  = findSpan(spans, "wait");
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(getInt64Attribute(wait, "gen_ai.engine.index"), 0);
}

TEST_F(PhaseSpanSynthesizerTest, PrefillRoleMarksPrefillAsProducer) {
    restartWithWorldRank(3);
    auto parent = createParentSpan("parent");
    auto timing = completedTiming(2000000, 2003000, 2050000, 2051000, 2060000, 42);

    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, /*request_ok=*/true);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans   = span_data_->GetSpans();
    auto* prefill = findSpan(spans, "prefill");
    ASSERT_NE(prefill, nullptr);
    EXPECT_EQ(getStringAttribute(prefill, "gen_ai.pd_role"), "producer");
    EXPECT_EQ(getInt64Attribute(prefill, "gen_ai.engine.index"), 3);
    auto* prefill_wait = findSpan(spans, "wait");
    ASSERT_NE(prefill_wait, nullptr);
    EXPECT_EQ(prefill_wait->GetAttributes().count("gen_ai.pd_role"), 0u);
}

TEST_F(PhaseSpanSynthesizerTest, DecodeRoleMarksDecodeAsConsumer) {
    restartWithWorldRank(5);
    auto parent = createParentSpan("parent");
    auto timing = completedTiming(3000000, 3002000, 2999000, 3200000, 3205000, 42);

    synthesizePhaseSpans(parent, timing, PhaseRole::Decode, /*request_ok=*/true);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans  = span_data_->GetSpans();
    auto* decode = findSpan(spans, "decode");
    ASSERT_NE(decode, nullptr);
    EXPECT_EQ(getStringAttribute(decode, "gen_ai.pd_role"), "consumer");
    EXPECT_EQ(getInt64Attribute(decode, "gen_ai.engine.index"), 5);
    auto* decode_wait = findSpan(spans, "wait");
    ASSERT_NE(decode_wait, nullptr);
    EXPECT_EQ(decode_wait->GetAttributes().count("gen_ai.pd_role"), 0u);
}

// A truncated phase still identifies its engine and role: failure analysis by
// engine index is exactly when these attributes matter most.
TEST_F(PhaseSpanSynthesizerTest, TruncatedDecodeKeepsEngineIndexAndConsumerRole) {
    restartWithWorldRank(5);
    auto parent = createParentSpan("parent");

    PhaseTiming timing;
    timing.begin_time_us           = 3000000;
    timing.running_started         = true;
    timing.running_started_time_us = 3002000;
    timing.synthesis_end_time_us   = 3100000;
    timing.request_id              = 42;
    timing.error_type              = "Cancelled";
    synthesizePhaseSpans(parent, timing, PhaseRole::Decode, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans  = span_data_->GetSpans();
    auto* decode = findSpan(spans, "decode");
    ASSERT_NE(decode, nullptr);
    EXPECT_EQ(decode->GetStatus(), trace_api::StatusCode::kError);
    EXPECT_EQ(getStringAttribute(decode, "gen_ai.pd_role"), "consumer");
    EXPECT_EQ(getInt64Attribute(decode, "gen_ai.engine.index"), 5);
}

// load_cache is a transfer window, not a compute phase: it identifies the engine
// but claims no producer/consumer role.
TEST_F(PhaseSpanSynthesizerTest, KvLoadSpanCarriesEngineIndexWithoutPdRole) {
    restartWithWorldRank(9);
    auto parent = createParentSpan("rtp_llm.decode_remote_generate");

    synthesizeKvLoadSpan(parent, 4000000, 4069000, 42, /*ok=*/true);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto  spans = span_data_->GetSpans();
    auto* load  = findSpan(spans, "load_cache");
    ASSERT_NE(load, nullptr);
    EXPECT_EQ(getInt64Attribute(load, "gen_ai.engine.index"), 9);
    EXPECT_EQ(load->GetAttributes().count("gen_ai.pd_role"), 0u);
}

TEST_F(PhaseSpanSynthesizerTest, ZeroWaitSkipsWaitSpan) {
    auto parent = createParentSpan("parent");

    auto timing = completedTiming(1000000, 1000000, 1010000, 1050000, 1051000);

    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, /*request_ok=*/true);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();

    // 1 parent + 2 children (prefill + decode, no wait) = 3 spans
    ASSERT_EQ(spans.size(), 3u);
    EXPECT_EQ(findSpan(spans, "wait"), nullptr);
    EXPECT_NE(findSpan(spans, "prefill"), nullptr);
    EXPECT_NE(findSpan(spans, "decode"), nullptr);
}

TEST_F(PhaseSpanSynthesizerTest, InvalidTimingProducesNoSpans) {
    auto parent = createParentSpan("parent");

    // begin_time_us = 0 -> guard triggers
    PhaseTiming timing;
    timing.begin_time_us         = 0;
    timing.synthesis_end_time_us = 100000;

    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();

    // Only the parent span
    ASSERT_EQ(spans.size(), 1u);
    EXPECT_EQ(spans[0]->GetName(), "parent");
}

TEST_F(PhaseSpanSynthesizerTest, NullParentIsSafe) {
    // Must not crash with null parent
    PhaseTiming timing;
    timing.begin_time_us         = 1000000;
    timing.synthesis_end_time_us = 1100000;

    synthesizePhaseSpans(nullptr, timing, PhaseRole::Fusion, /*request_ok=*/false);

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    EXPECT_EQ(spans.size(), 0u);
}

TEST_F(PhaseSpanSynthesizerTest, KvLoadSpanCoversLoadWindowOnSuccess) {
    auto parent         = createParentSpan("rtp_llm.decode_remote_generate");
    auto parent_span_id = parent->GetContext().span_id();

    // load window [4000000, 4069000): 69ms KV-arrival wait
    // Even if the caller supplies NONE_ERROR, a successful operation must not
    // carry any error classification attributes.
    synthesizeKvLoadSpan(parent, 4000000, 4069000, 42, /*ok=*/true, nullptr, 0, "NONE_ERROR");
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 2u);

    auto* load = findSpan(spans, "load_cache");
    ASSERT_NE(load, nullptr);
    EXPECT_EQ(load->GetSpanKind(), trace_api::SpanKind::kInternal);
    EXPECT_EQ(load->GetParentSpanId(), parent_span_id);
    EXPECT_EQ(load->GetStartTime().time_since_epoch().count(), int64_t(4000000) * 1000);
    EXPECT_EQ(load->GetDuration().count(), int64_t(69000) * 1000);
    EXPECT_EQ(getStringAttribute(load, "request_id"), "42");
    EXPECT_EQ(load->GetAttributes().count("rtp_llm.request_id"), 0u);
    EXPECT_EQ(load->GetStatus(), trace_api::StatusCode::kOk);
    EXPECT_EQ(load->GetDescription(), "");
    EXPECT_EQ(load->GetAttributes().count("rtp_llm.error.code"), 0u);
    EXPECT_EQ(load->GetAttributes().count("rtp_llm.error.reason"), 0u);
}

TEST_F(PhaseSpanSynthesizerTest, KvLoadSpanMarksErrorOnFailure) {
    auto parent = createParentSpan("rtp_llm.decode_remote_generate");

    // Failure exit (e.g. CACHE_STORE_LOAD_BUFFER_TIMEOUT): span still
    // synthesized so the timeout window stays visible, but status = kError.
    synthesizeKvLoadSpan(parent,
                         4000000,
                         31000000,
                         42,
                         /*ok=*/false,
                         "DependencyFailure",
                         8307,
                         "CACHE_STORE_LOAD_BUFFER_TIMEOUT");
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 2u);

    auto* load = findSpan(spans, "load_cache");
    ASSERT_NE(load, nullptr);
    EXPECT_EQ(load->GetStatus(), trace_api::StatusCode::kError);
    EXPECT_EQ(load->GetDescription(), "KV cache loading timed out while waiting for a buffer");
    EXPECT_EQ(getStringAttribute(load, "error.type"), "DependencyFailure");
    EXPECT_EQ(getInt64Attribute(load, "rtp_llm.error.code"), 8307);
    EXPECT_EQ(getStringAttribute(load, "rtp_llm.error.reason"), "CACHE_STORE_LOAD_BUFFER_TIMEOUT");
}

TEST_F(PhaseSpanSynthesizerTest, KvLoadSpanUsesLowCardinalityCancelledType) {
    auto parent = createParentSpan("rtp_llm.decode_remote_generate");

    synthesizeKvLoadSpan(parent,
                         4000000,
                         4069000,
                         42,
                         /*ok=*/false,
                         "Cancelled",
                         8100,
                         "CANCELLED");
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    const auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 2u);
    auto* load = findSpan(spans, "load_cache");
    ASSERT_NE(load, nullptr);
    EXPECT_EQ(load->GetStatus(), trace_api::StatusCode::kError);
    EXPECT_EQ(load->GetDescription(), "KV cache loading was cancelled");
    EXPECT_EQ(getStringAttribute(load, "error.type"), "Cancelled");
    EXPECT_EQ(getInt64Attribute(load, "rtp_llm.error.code"), 8100);
    EXPECT_EQ(getStringAttribute(load, "rtp_llm.error.reason"), "CANCELLED");
}

TEST_F(PhaseSpanSynthesizerTest, KvLoadSpanInvalidWindowIsSkipped) {
    auto parent = createParentSpan("rtp_llm.decode_remote_generate");

    synthesizeKvLoadSpan(parent, 0, 4069000, 42, true);         // begin unset
    synthesizeKvLoadSpan(parent, 4069000, 4000000, 42, true);   // end < begin
    synthesizeKvLoadSpan(nullptr, 4000000, 4069000, 42, true);  // null parent
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 1u);  // parent only
}

TEST_F(PhaseSpanSynthesizerTest, FailureBeforeRunningTruncatesWait) {
    auto parent = createParentSpan("parent");

    PhaseTiming timing;
    timing.begin_time_us         = 1000000;
    timing.synthesis_end_time_us = 1100000;
    timing.request_id            = 42;
    timing.error_type            = "DeadlineExceeded";
    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 2u);
    auto* wait = findSpan(spans, "wait");
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->GetDuration().count(), int64_t(100000) * 1000);
    EXPECT_EQ(wait->GetStatus(), trace_api::StatusCode::kError);
    EXPECT_EQ(wait->GetDescription(), "Request deadline was exceeded while waiting for execution");
    EXPECT_TRUE(getBoolAttribute(wait, "rtp_llm.phase.truncated"));
    EXPECT_EQ(getStringAttribute(wait, "error.type"), "DeadlineExceeded");
}

TEST_F(PhaseSpanSynthesizerTest, DependencyFailureBeforeRunningExplainsTruncatedWait) {
    auto parent = createParentSpan("parent");

    PhaseTiming timing;
    timing.begin_time_us         = 1000000;
    timing.synthesis_end_time_us = 1100000;
    timing.request_id            = 42;
    timing.error_type            = "DependencyFailure";
    synthesizePhaseSpans(parent, timing, PhaseRole::Decode, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 2u);
    auto* wait = findSpan(spans, "wait");
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->GetStatus(), trace_api::StatusCode::kError);
    EXPECT_EQ(wait->GetDescription(), "Request stopped before execution because a dependency failed");
    EXPECT_TRUE(getBoolAttribute(wait, "rtp_llm.phase.truncated"));
    EXPECT_EQ(getStringAttribute(wait, "error.type"), "DependencyFailure");
}

TEST_F(PhaseSpanSynthesizerTest, FusionFailureBeforeFirstTokenTruncatesPrefill) {
    auto parent = createParentSpan("parent");

    PhaseTiming timing;
    timing.begin_time_us           = 1000000;
    timing.running_started         = true;
    timing.running_started_time_us = 1005000;
    timing.synthesis_end_time_us   = 1040000;
    timing.error_type              = "DeadlineExceeded";
    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 3u);
    auto* wait    = findSpan(spans, "wait");
    auto* prefill = findSpan(spans, "prefill");
    ASSERT_NE(wait, nullptr);
    ASSERT_NE(prefill, nullptr);
    EXPECT_EQ(wait->GetStatus(), trace_api::StatusCode::kOk);
    EXPECT_EQ(getStringAttribute(wait, "error.type"), "");
    EXPECT_EQ(prefill->GetStatus(), trace_api::StatusCode::kError);
    EXPECT_EQ(prefill->GetDescription(), "Prefill exceeded the request deadline");
    EXPECT_EQ(prefill->GetDuration().count(), int64_t(35000) * 1000);
    EXPECT_TRUE(getBoolAttribute(prefill, "rtp_llm.phase.truncated"));
    EXPECT_EQ(getStringAttribute(prefill, "error.type"), "DeadlineExceeded");
    EXPECT_EQ(findSpan(spans, "decode"), nullptr);
}

TEST_F(PhaseSpanSynthesizerTest, FusionFailureAfterFirstTokenTruncatesDecode) {
    auto parent = createParentSpan("parent");

    PhaseTiming timing;
    timing.begin_time_us           = 1000000;
    timing.running_started         = true;
    timing.running_started_time_us = 1005000;
    timing.first_token_committed   = true;
    timing.first_token_time_us     = 1020000;
    timing.synthesis_end_time_us   = 1080000;
    timing.error_type              = "Cancelled";
    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 4u);
    auto* prefill = findSpan(spans, "prefill");
    auto* decode  = findSpan(spans, "decode");
    ASSERT_NE(prefill, nullptr);
    ASSERT_NE(decode, nullptr);
    EXPECT_EQ(prefill->GetStatus(), trace_api::StatusCode::kOk);
    EXPECT_EQ(getStringAttribute(prefill, "error.type"), "");
    EXPECT_EQ(decode->GetStatus(), trace_api::StatusCode::kError);
    EXPECT_EQ(decode->GetDescription(), "Decode was cancelled");
    EXPECT_EQ(decode->GetDuration().count(), int64_t(60000) * 1000);
    EXPECT_TRUE(getBoolAttribute(decode, "rtp_llm.phase.truncated"));
    EXPECT_EQ(getStringAttribute(decode, "error.type"), "Cancelled");
}

TEST_F(PhaseSpanSynthesizerTest, FusionTransportFailureAfterGenerateDoneKeepsPhasesOk) {
    auto parent = createParentSpan("parent");
    auto timing = completedTiming(1000000, 1005000, 1020000, 1100000, 1200000);

    synthesizePhaseSpans(parent, timing, PhaseRole::Fusion, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 4u);
    auto* decode = findSpan(spans, "decode");
    ASSERT_NE(decode, nullptr);
    EXPECT_EQ(decode->GetStatus(), trace_api::StatusCode::kOk);
    EXPECT_EQ(decode->GetDuration().count(), int64_t(80000) * 1000);
    EXPECT_EQ(decode->GetAttributes().count("rtp_llm.phase.truncated"), 0u);
    EXPECT_EQ(decode->GetAttributes().count("error.type"), 0u);
}

TEST_F(PhaseSpanSynthesizerTest, PrefillFailureAfterFirstTokenKeepsLocalPhaseOk) {
    auto parent = createParentSpan("parent");

    PhaseTiming timing;
    timing.begin_time_us           = 1000000;
    timing.running_started         = true;
    timing.running_started_time_us = 1005000;
    timing.first_token_committed   = true;
    timing.first_token_time_us     = 1020000;
    timing.synthesis_end_time_us   = 1080000;
    synthesizePhaseSpans(parent, timing, PhaseRole::Prefill, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 3u);
    auto* prefill = findSpan(spans, "prefill");
    ASSERT_NE(prefill, nullptr);
    EXPECT_EQ(prefill->GetStatus(), trace_api::StatusCode::kOk);
    EXPECT_EQ(prefill->GetAttributes().count("rtp_llm.phase.truncated"), 0u);
    EXPECT_EQ(prefill->GetAttributes().count("error.type"), 0u);
    EXPECT_EQ(findSpan(spans, "decode"), nullptr);
}

TEST_F(PhaseSpanSynthesizerTest, DecodeFailureBeforeGenerateDoneTruncatesDecode) {
    auto parent = createParentSpan("parent");

    PhaseTiming timing;
    timing.begin_time_us           = 3000000;
    timing.running_started         = true;
    timing.running_started_time_us = 3002000;
    timing.first_token_committed   = true;
    timing.first_token_time_us     = 2999000;
    timing.synthesis_end_time_us   = 3100000;
    timing.error_type              = "Cancelled";
    synthesizePhaseSpans(parent, timing, PhaseRole::Decode, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 3u);
    auto* decode = findSpan(spans, "decode");
    ASSERT_NE(decode, nullptr);
    EXPECT_EQ(decode->GetStatus(), trace_api::StatusCode::kError);
    EXPECT_EQ(decode->GetDuration().count(), int64_t(98000) * 1000);
    EXPECT_TRUE(getBoolAttribute(decode, "rtp_llm.phase.truncated"));
    EXPECT_EQ(getStringAttribute(decode, "error.type"), "Cancelled");
}

TEST_F(PhaseSpanSynthesizerTest, DecodeTransportFailureAfterGenerateDoneKeepsDecodeOk) {
    auto parent = createParentSpan("parent");
    auto timing = completedTiming(3000000, 3002000, 2999000, 3100000, 3200000);

    synthesizePhaseSpans(parent, timing, PhaseRole::Decode, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 3u);
    auto* decode = findSpan(spans, "decode");
    ASSERT_NE(decode, nullptr);
    EXPECT_EQ(decode->GetStatus(), trace_api::StatusCode::kOk);
    EXPECT_EQ(decode->GetDuration().count(), int64_t(98000) * 1000);
    EXPECT_EQ(decode->GetAttributes().count("rtp_llm.phase.truncated"), 0u);
    EXPECT_EQ(decode->GetAttributes().count("error.type"), 0u);
}

TEST_F(PhaseSpanSynthesizerTest, InvalidProgressIsSkippedWithoutClamping) {
    auto parent = createParentSpan("parent");

    PhaseTiming invalid_running;
    invalid_running.begin_time_us           = 1000000;
    invalid_running.running_started         = true;
    invalid_running.running_started_time_us = 1100001;
    invalid_running.synthesis_end_time_us   = 1100000;
    synthesizePhaseSpans(parent, invalid_running, PhaseRole::Fusion, /*request_ok=*/false);

    PhaseTiming invalid_done;
    invalid_done.begin_time_us           = 2000000;
    invalid_done.running_started         = true;
    invalid_done.running_started_time_us = 2005000;
    invalid_done.generation_done         = true;
    invalid_done.generation_done_time_us = 2200001;
    invalid_done.synthesis_end_time_us   = 2200000;
    synthesizePhaseSpans(parent, invalid_done, PhaseRole::Decode, /*request_ok=*/false);
    parent->End();

    EXPECT_TRUE(TelemetryRuntime::shutdown(5000));
    auto spans = span_data_->GetSpans();
    ASSERT_EQ(spans.size(), 2u);
    auto* wait = findSpan(spans, "wait");
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->GetStartTime().time_since_epoch().count(), int64_t(2000000) * 1000);
    EXPECT_EQ(findSpan(spans, "decode"), nullptr);
}

TEST_F(PhaseSpanSynthesizerTest, SynthesisScopeReportsNormalAndExceptionExit) {
    bool normal_unwinding = true;
    {
        PhaseSpanSynthesisScope scope([&](bool unwinding) { normal_unwinding = unwinding; });
    }
    EXPECT_FALSE(normal_unwinding);

    bool exception_unwinding = false;
    try {
        PhaseSpanSynthesisScope scope([&](bool unwinding) { exception_unwinding = unwinding; });
        throw std::runtime_error("boom");
    } catch (const std::runtime_error&) {}
    EXPECT_TRUE(exception_unwinding);
}

TEST_F(PhaseSpanSynthesizerTest, SynthesisScopeIsFailOpen) {
    {
        PhaseSpanSynthesisScope scope([](bool) { throw std::runtime_error("boom"); });
    }
    { PhaseSpanSynthesisScope scope(nullptr); }
}

}  // namespace

}  // namespace telemetry
}  // namespace rtp_llm
