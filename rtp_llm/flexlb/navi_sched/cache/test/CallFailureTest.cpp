#include <thread>
#include <atomic>
#include "unittest/unittest.h"
#include "autil/EnvUtil.h"
#include "autil/Scope.h"
#include "data/BlockingCall.h"
#include "graph/Runtime.h"
#include "resource/ChannelR.h"
#include "navi/builder/GraphBuilder.h"
#include "navi/engine/Navi.h"
#include "navi/engine/NaviUserResult.h"
#include "common/Metrics.h"
#include "kmonitor/client/KMonitorFactory.h"
#include "kmonitor/client/core/MetricsConfig.h"
#include "kmonitor/client/test/MetricsTestUtil.h"

namespace navi_sched {
namespace cache {
TEST(CallFailureTest, MissingSlotsDeadlineAndNullCallbackAreDistinct) {
    BlockingCall call(4);
    auto good = std::make_shared<OperationData>();
    call.run(0, good);
    call.runWithFailure(1, nullptr, {CallFailureReason::STREAM_CLOSED, navi::EC_ABORT});
    call.runWithFailure(2, nullptr, {CallFailureReason::STREAM_CLOSED, 0});
    auto result = call.wait(autil::TimeUtility::monotonicTimeUs() - 1);
    ASSERT_EQ(good, result.replies[0]);
    EXPECT_EQ(CallFailureReason::NONE, result.failures[0].reason);
    EXPECT_EQ(CallFailureReason::STREAM_CLOSED, result.failures[1].reason);
    EXPECT_EQ(navi::EC_ABORT, result.failures[1].naviError);
    EXPECT_EQ(CallFailureReason::DEADLINE, result.failures[3].reason);
    EXPECT_EQ(0, result.failures[3].naviError);
    EXPECT_EQ(CallFailureReason::STREAM_CLOSED, result.failures[2].reason);
    EXPECT_EQ(0, result.failures[2].naviError);
    // A late stream event cannot overwrite the caller's already-retired result.
    call.runWithFailure(3, nullptr, {CallFailureReason::STREAM_CLOSED, navi::EC_ABORT});
    EXPECT_EQ(CallFailureReason::DEADLINE, result.failures[3].reason);
}
TEST(CallFailureTest, DuplicateAndWrongIndicesCannotReclassifyCompletion) {
    BlockingCall call(1);
    call.runWithFailure(9, nullptr, {CallFailureReason::STREAM_CLOSED, 7});
    call.runWithFailure(0, nullptr, {CallFailureReason::STREAM_CLOSED, 8});
    call.run(0, std::make_shared<OperationData>());
    const auto result = call.wait(autil::TimeUtility::monotonicTimeUs() - 1);
    ASSERT_FALSE(result.replies[0]);
    EXPECT_EQ(CallFailureReason::STREAM_CLOSED, result.failures[0].reason);
    EXPECT_EQ(8, result.failures[0].naviError);
}
TEST(CallFailureTest, ConcurrentDispatchKeepsClosureAndIndexOwnership) {
    auto first = std::make_shared<BlockingCall>(128);
    auto second = std::make_shared<BlockingCall>(128);
    const auto deliver = [&](size_t parity) {
        for (size_t i = parity; i < 128; i += 4) {
            ReplyData a;
            a.closure = first; a.index = i;
            a.reply = std::make_shared<OperationData>(); a.reply->bytes = "first:" + std::to_string(i);
            a.dispatch();
            ReplyData b;
            b.closure = second; b.index = 127 - i;
            b.failure = {CallFailureReason::STREAM_CLOSED, 17}; b.dispatch();
        }
    };
    std::vector<std::thread> threads;
    for (size_t i = 0; i < 4; ++i) { threads.emplace_back(deliver, i); }
    for (auto &thread : threads) { thread.join(); }
    const auto a = first->wait(autil::TimeUtility::monotonicTimeUs() - 1);
    const auto b = second->wait(autil::TimeUtility::monotonicTimeUs() - 1);
    for (size_t i = 0; i < 128; ++i) {
        ASSERT_TRUE(a.replies[i]); EXPECT_EQ("first:" + std::to_string(i), a.replies[i]->bytes);
        EXPECT_EQ(CallFailureReason::NONE, a.failures[i].reason);
        EXPECT_FALSE(b.replies[i]); EXPECT_EQ(CallFailureReason::STREAM_CLOSED, b.failures[i].reason);
        EXPECT_EQ(17, b.failures[i].naviError);
    }
}
class OldClosure : public CallClosure {
public:
    void run(size_t index, const std::shared_ptr<OperationData> &reply) override {
        receivedIndex = index; received = reply; waiter.run(0, std::make_shared<OperationData>());
    }
    BlockingCall waiter{1};
    size_t receivedIndex = 99;
    std::shared_ptr<OperationData> received;
};
TEST(CallFailureTest, OldClosureRemainsSourceAndDispatchCompatible) {
    auto old = std::make_shared<OldClosure>();
    ReplyData reply; reply.closure = old; reply.index = 7;
    reply.failure = {CallFailureReason::STREAM_CLOSED, navi::EC_ABORT}; reply.dispatch();
    auto done = old->waiter.wait(autil::TimeUtility::monotonicTimeUs() - 1);
    EXPECT_EQ(7, old->receivedIndex); EXPECT_FALSE(old->received); ASSERT_TRUE(done.replies[0]);
}
TEST(CallFailureTest, RealNaviDispatchPropagatesClosedEcAndDoesNotMixConcurrentCalls) {
    kmonitor::KMonitorFactory::Shutdown();
    kmonitor::MetricsConfig metricsConfig;
    metricsConfig.set_tenant_name("default"); metricsConfig.set_service_name("call_reason_integration");
    metricsConfig.set_sink_address("127.0.0.1:4141"); metricsConfig.set_manually_mode(true); metricsConfig.set_inited(true);
    ASSERT_TRUE(kmonitor::KMonitorFactory::Init(metricsConfig)); kmonitor::KMonitorFactory::Start();
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    autil::EnvGuard service("NAVI_SCHED_CACHE_KMON_SERVICE", "call_reason_integration");
    const std::string serverConfig = R"({"version":0,"config_path":".",
      "engine_config":{"disable_perf":true,"disable_symbol_table":true},
      "biz_config":{"call_failure_server":{"part_count":1,"part_ids":[0],
      "kernel_list":["navi_sched.cache.stream_k"],"resource_list":["navi_sched.cache.store_r"],
      "resource_config":[{"name":"navi_sched.cache.store_r","config":{"container_bytes":65536,"execution_reserve_bytes":4096,"ttl_us":1000000}}]}},
      "resource_config":[{"name":"navi.buildin.gig_client","config":{"init_config":{"subscribe_config":{"local":[]}}}}]})";
    const std::string clientConfig = R"({"version":0,"config_path":".",
      "engine_config":{"disable_perf":true,"disable_symbol_table":true},
      "biz_config":{"navi_sched.cache.client":{"part_count":1,"part_ids":[0],
      "kernel_list":["navi_sched.cache.channel_manager_k","navi_sched.cache.channel_dispatch_k",
                     "navi_sched.cache.channel_source_k","navi_sched.cache.channel_sink_k"]}},
      "resource_config":[{"name":"navi.buildin.gig_client","config":{"init_config":{"subscribe_config":{"local":[]}}}}]})";
    {
        Runtime server, client;
        server.start("call_reason_server", "call_failure_server", serverConfig, 0);
        client.start("call_reason_client", "navi_sched.cache.client", clientConfig, 0);
        autil::ScopeGuard stop([&] { client.stop(); server.stop(); });
        const Node node{"127.0.0.1", server.port(), "call_failure_server"};
        std::atomic<size_t> failures{0};
        const auto request = [&](size_t writer) {
            for (size_t batch = 0; batch < 8; ++batch) {
                std::vector<std::shared_ptr<OperationData>> requests;
                for (size_t slot = 0; slot < 8; ++slot) {
                    auto op = std::make_shared<OperationData>(); op->action = Action::LIST;
                    op->keyHash = sha256(std::to_string(writer) + ":" + std::to_string(batch) + ":" + std::to_string(slot));
                    requests.push_back(op);
                }
                try {
                    auto replies = client.call(std::vector<Node>(requests.size(), node), requests, 5000);
                    for (size_t i = 0; i < replies.size(); ++i) {
                        if (!replies[i] || replies[i]->status || replies[i]->keyHash != requests[i]->keyHash) { ++failures; }
                    }
                } catch (...) { ++failures; }
            }
        };
        std::vector<std::thread> writers;
        for (size_t i = 0; i < 4; ++i) { writers.emplace_back(request, i); }
        for (auto &writer : writers) { writer.join(); }
        EXPECT_EQ(0, failures.load()) << "real concurrent Navi dispatch mixed or lost replies";
        // A real remote graph rejects a nonexistent biz. This must complete
        // through the stream closure, rather than waiting for the caller budget.
        auto op = std::make_shared<OperationData>(); op->action = Action::LIST; op->keyHash = sha256("missing-biz");
        const auto begin = autil::TimeUtility::monotonicTimeUs();
        auto missing = client.call({Node{"127.0.0.1", server.port(), "missing_call_failure_biz"}}, {op}, 5000);
        ASSERT_EQ(1, missing.size()); EXPECT_FALSE(missing[0]);
        EXPECT_LT(autil::TimeUtility::monotonicTimeUs() - begin, 4000000);
        kmonitor::MetricsData *data = nullptr;
        kmonitor::MetricsTestUtil::getMetricsData(client._metrics.events.get(), "call_reason_integration.cache.call_failure_qps", data);
        ASSERT_NE(nullptr, data);
        bool foundClosed = false;
        for (const auto &entry : data->metric_map_) {
            const auto &tags = entry.second.first->GetTagsMap();
            auto reason = tags.find("failure_reason"), ec = tags.find("navi_ec");
            if (reason != tags.end() && reason->second == "stream_closed" && ec != tags.end() && ec->second != "0") {
                foundClosed = true;
            }
        }
        EXPECT_TRUE(foundClosed) << "native Completion error must reach controlled closure metrics";
    }
    kmonitor::KMonitorFactory::Shutdown();
}
TEST(CallFailureTest, FailureMetricIsSeparateFromExistingOperationDimensions) {
    kmonitor::KMonitorFactory::Shutdown(); kmonitor::MetricsConfig config;
    config.set_tenant_name("default"); config.set_service_name("call_reason_test");
    config.set_sink_address("127.0.0.1:4141"); config.set_manually_mode(true); config.set_inited(true);
    ASSERT_TRUE(kmonitor::KMonitorFactory::Init(config)); kmonitor::KMonitorFactory::Start();
    {
        auto reporter = std::make_shared<kmonitor::MetricsReporter>("", kmonitor::MetricsTags());
        reportOperation(reporter, 6, 100, 0, 41);
        reportCallFailure(reporter, 6, {CallFailureReason::DEADLINE, 0});
        reportCallFailure(reporter, 0, {CallFailureReason::STREAM_CLOSED, navi::EC_ABORT});
        const kmonitor::MetricsTags unchanged(std::map<std::string,std::string>{{"operation","1"},{"status","100"}});
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(), "call_reason_test.cache.operation_qps", &unchanged, 1);
        const kmonitor::MetricsTags deadline(std::map<std::string,std::string>{{"operation","1"},{"status","100"},{"failure_reason","deadline"},{"navi_ec","0"}});
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(), "call_reason_test.cache.call_failure_qps", &deadline, 1);
        const kmonitor::MetricsTags closed(std::map<std::string,std::string>{{"operation","0"},{"status","100"},{"failure_reason","stream_closed"},{"navi_ec",std::to_string(navi::EC_ABORT)}});
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(), "call_reason_test.cache.call_failure_qps", &closed, 1);
    }
    kmonitor::KMonitorFactory::Shutdown();
}
} // namespace cache
} // namespace navi_sched
