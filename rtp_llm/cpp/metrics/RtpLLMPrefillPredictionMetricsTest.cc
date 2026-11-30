#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "kmonitor/client/common/MinMaxCalculator.h"
#include "kmonitor/client/core/MetricsCollector.h"

#include <gtest/gtest.h>
#include <map>
#include <string>

namespace rtp_llm {

TEST(PrefillPredictionMetricsTest, ReportsPairedSamplesAndAbsoluteGapBeforeAggregation) {
    auto monitor = std::make_shared<kmonitor::KMonitor>("prefill_prediction_test");
    monitor->SetServiceName("");
    kmonitor::MetricsReporter      reporter(monitor, "", kmonitor::MetricsTags());
    RtpLLMExecutorMetricsCollector batch;
    reporter.report<RtpLLMExecutorMetrics, RtpLLMExecutorMetricsCollector>(nullptr, &batch);
    batch.model_forward_us = 4500;
    for (double predicted_ms : {0.0, 4.5, 9.0}) {
        batch.prefill_predicted_ms = predicted_ms;
        reporter.report<RtpLLMExecutorMetrics, RtpLLMExecutorMetricsCollector>(nullptr, &batch);
    }

    kmonitor::MetricsCollector snapshot;
    monitor->GetMetrics(&snapshot, {kmonitor::NORMAL}, 10000);
    std::map<std::string, std::string> values;
    for (const auto* record : snapshot.GetRecords().getRecords()) {
        for (const auto* value : record->Values()) {
            ASSERT_TRUE(values.emplace(value->Name(), value->Value()).second);
        }
    }
    auto summary = [](std::initializer_list<double> samples) {
        kmonitor::MinMaxCalculator stats;
        for (double sample : samples)
            stats.Add(sample);
        return stats.ToString();
    };
    const std::map<std::string, std::string> expected = {
        {"rtp_llm_model_forward_us", summary({4500, 4500, 4500})},
        {"rtp_llm_prefill_predicted_ms", summary({0, 4.5, 9})},
        {"rtp_llm_prefill_actual_ms", summary({4.5, 4.5, 4.5})},
        {"rtp_llm_prefill_predict_abs_gap_ms", summary({4.5, 0, 4.5})},
    };
    EXPECT_EQ(values, expected);
}

}  // namespace rtp_llm
