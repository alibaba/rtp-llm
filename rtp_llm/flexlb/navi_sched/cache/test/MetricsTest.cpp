#include <chrono>
#include <thread>

#include "unittest/unittest.h"
#include "autil/EnvUtil.h"
#include "autil/TimeUtility.h"
#include "common/Metrics.h"
#include "graph/Runtime.h"
#include "resource/StoreR.h"
#include "kmonitor/client/KMonitorFactory.h"
#include "kmonitor/client/core/MetricsConfig.h"
#include "kmonitor/client/core/MetricsCollector.h"
#include "kmonitor/client/common/Util.h"
#include "kmonitor/client/test/MetricsTestUtil.h"
#include "navi/engine/Navi.h"

namespace navi_sched {
namespace cache {
TEST(CacheMetricsTest, ReportsBoundedOperationTagsAndCapacity) {
    kmonitor::KMonitorFactory::Shutdown();
    kmonitor::MetricsConfig config;
    config.set_tenant_name("default");
    config.set_service_name("cache_metrics_test");
    config.set_sink_address("127.0.0.1:4141");
    config.set_manually_mode(true);
    config.set_inited(true);
    ASSERT_TRUE(kmonitor::KMonitorFactory::Init(config));
    kmonitor::KMonitorFactory::Start();
    {
        auto reporter = std::make_shared<kmonitor::MetricsReporter>("", kmonitor::MetricsTags());
        reportCapacity(reporter, 4096, 3072);
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(),
            "cache_metrics_test.cache.budget_bytes", nullptr, 4096);
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(),
            "cache_metrics_test.cache.remaining_bytes", nullptr, 3072);
        const auto checkIdleSnapshots = [&](const std::string &name, double expected) {
            kmonitor::MetricsData *data = nullptr;
            kmonitor::MetricsTestUtil::getMetricsData(reporter.get(), name, data);
            ASSERT_NE(nullptr, data);
            const auto found = data->metric_map_.find(reporter->_tags.Hashcode());
            ASSERT_TRUE(found != data->metric_map_.end());
            auto *metric = found->second.second;
            ASSERT_NE(nullptr, metric);
            for (size_t period = 0; period < 3; ++period) {
                kmonitor::MetricsRecord record(std::make_shared<kmonitor::MetricsInfo>(name),
                                              kmonitor::MetricsTagsPtr(), period);
                metric->Snapshot(&record);
                ASSERT_EQ(1, record.Values().size()) << "idle capacity snapshot disappeared";
                ASSERT_DOUBLE_EQ(expected, std::stod(record.Values()[0]->Value()));
            }
        };
        ASSERT_NO_FATAL_FAILURE(checkIdleSnapshots("cache_metrics_test.cache.budget_bytes", 4096));
        ASSERT_NO_FATAL_FAILURE(checkIdleSnapshots("cache_metrics_test.cache.remaining_bytes", 3072));
        reportCapacity(reporter, 4096, 0);
        ASSERT_NO_FATAL_FAILURE(checkIdleSnapshots("cache_metrics_test.cache.remaining_bytes", 0));
        reportCapacity(reporter, 4096, 3072);
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(),
            "cache_metrics_test.cache.used_bytes", nullptr, 1024);
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(),
            "cache_metrics_test.cache.utilization_pct", nullptr, 25);
        reportClientKeys({reporter, reporter}, 2, 3072, 2048, true);
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(),
            "cache_metrics_test.cache.client_written_keys", nullptr, 2);
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(),
            "cache_metrics_test.cache.client_written_key_bytes", nullptr, 2048);
        reportClientOperation(reporter, 0, 0, 1024, 33.5);
        const kmonitor::MetricsTags writeTags(std::map<std::string, std::string>{
            {"operation", "0"}, {"status", "0"}});
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(),
            "cache_metrics_test.cache.client_operation_latency_ms", &writeTags, 33.5);
        reportOperation(reporter, 0, 0, 1024, 1.5);
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(),
            "cache_metrics_test.cache.chunk_write_bytes", &writeTags, 1024);
        reportOperation(reporter, 1, 100, 0, 12.5);
        const kmonitor::MetricsTags tags(std::map<std::string, std::string>{
            {"operation", "1"}, {"status", "100"}});
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(),
            "cache_metrics_test.cache.operation_latency_ms", &tags, 12.5);
    }
    kmonitor::KMonitorFactory::Shutdown();
}

class CacheRuntimeMetricsTest : public testing::Test {
public:
    void SetUp() override {
        kmonitor::KMonitorFactory::Shutdown();
        kmonitor::MetricsConfig config;
        config.set_tenant_name("default");
        config.set_service_name("navi_sched");
        config.set_sink_address("127.0.0.1:4141");
        config.set_manually_mode(true);
        config.set_inited(true);
        ASSERT_TRUE(kmonitor::KMonitorFactory::Init(config));
        kmonitor::KMonitorFactory::Start();
    }
    void TearDown() override { kmonitor::KMonitorFactory::Shutdown(); }
};

TEST_F(CacheRuntimeMetricsTest, ClosedWritersRemainObservableThroughTheNextSample) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    autil::EnvGuard service("NAVI_SCHED_CACHE_KMON_SERVICE", "custom_cache");
    const kmonitor::MetricsTags writeTags(std::map<std::string, std::string>{
        {"operation", "0"}, {"status", "0"}});
    std::weak_ptr<kmonitor::MetricsReporter> closedClient;
    {
        auto writer = createMetrics("cache_client");
        reportClientOperation(writer.events, 0, 0, 25600, 1.0);
        reportClientKeys(writer, 1, 25600, 25600, true);
        closedClient = writer.live;
    }
    ASSERT_TRUE(closedClient.expired());
    auto reader = createMetrics("cache_client");
    kmonitor::MetricsTestUtil::checkMetricWithValue(reader.events.get(),
        "custom_cache.cache.client_operation_qps", &writeTags, 1);
    kmonitor::MetricsTestUtil::checkMetricWithValue(reader.events.get(),
        "custom_cache.cache.client_new_key_qps", nullptr, 1);
    reportClientKeys(reader, 0, 0, 0, false);
    kmonitor::MetricsTestUtil::checkMetricWithValue(reader.live.get(),
        "custom_cache.cache.client_written_keys", nullptr, 0);
}

TEST_F(CacheRuntimeMetricsTest, SharedApplicationIndexKeepsIdentityWhileIdle) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    autil::EnvGuard service("NAVI_SCHED_CACHE_KMON_SERVICE", "navi_sched");
    autil::EnvGuard app("HIPPO_APP", "cache-tag-test-app");
    autil::EnvGuard role("HIPPO_ROLE", "cache-tag-test-pod-role");
    autil::EnvGuard physical("HIPPO_SLAVE_IP", "10.0.0.1");
    autil::EnvGuard pod("POD_IP", "10.0.0.2");
    autil::EnvGuard deployment("NAVI_SCHED_CACHE_DEPLOYMENT_NAME", "cache-tag-test-deployment");
    for (const auto &name : {"cache_server", "cache_client"}) {
        auto metrics = createMetrics(name);
        const auto &reporter = metrics.live;
        ASSERT_TRUE(reporter);
        const kmonitor::MetricsTags expected(std::map<std::string, std::string>{
            {"hippo_app", "cache-tag-test-app"}, {"hippo_role", "cache-tag-test-pod-role"},
            {"deployment_name", "cache-tag-test-deployment"}, {"physical_host_ip", "10.0.0.1"},
            {"host_ip", "10.0.0.2"}, {"container_ip", "10.0.0.2"}, {"role", name}});
        ASSERT_EQ(expected.Hashcode(), reporter->_tags.Hashcode());
        kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(), "navi_sched.role.alive", nullptr, 1);
        const kmonitor::MetricsTags idleWriteTags(std::map<std::string, std::string>{{"operation", "0"}, {"status", "0"}});
        kmonitor::MetricsTestUtil::checkMetricWithValue(metrics.events.get(), "navi_sched.cache.operation_qps", &idleWriteTags, 0);
        if (std::string(name) == "cache_client") {
            kmonitor::MetricsTestUtil::checkMetricWithValue(metrics.events.get(), "navi_sched.cache.client_read_success_qps", nullptr, 0);
        } else {
            const kmonitor::MetricsTags idleEvictionTags(std::map<std::string, std::string>{{"reason", "eviction"}, {"record_type", "chunk"}});
            kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(), "navi_sched.cache.reclaim_qps", &idleEvictionTags, 0);
        }
        kmonitor::MetricsData *data = nullptr;
        kmonitor::MetricsTestUtil::getMetricsData(reporter.get(), "navi_sched.role.alive", data);
        ASSERT_NE(nullptr, data);
        auto found = data->metric_map_.find(expected.Hashcode());
        ASSERT_TRUE(found != data->metric_map_.end());
        for (size_t period = 0; period < 3; ++period) {
            kmonitor::MetricsRecord record(std::make_shared<kmonitor::MetricsInfo>("navi_sched.role.alive"),
                                          kmonitor::MetricsTagsPtr(), period);
            found->second.second->Snapshot(&record);
            ASSERT_EQ(1, record.Values().size()) << "idle application disappeared from suggestions";
            ASSERT_DOUBLE_EQ(1, std::stod(record.Values()[0]->Value()));
        }
    }
}

TEST_F(CacheRuntimeMetricsTest, MissingPodEnvDoesNotUsePhysicalHostAsContainer) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    autil::EnvGuard service("NAVI_SCHED_CACHE_KMON_SERVICE", "navi_sched");
    autil::EnvGuard physical("HIPPO_SLAVE_IP", "192.0.2.1");
    autil::EnvGuard pod("POD_IP", "");
    std::string actual;
    ASSERT_TRUE(kmonitor::Util::GetHostIP(actual));
    ASSERT_NE("192.0.2.1", actual);
    auto reporter = createMetrics("cache_server").live;
    ASSERT_TRUE(reporter);
    const auto &tags = reporter->_tags.GetTagsMap();
    ASSERT_EQ(actual, tags.at("host_ip"));
    ASSERT_EQ(actual, tags.at("container_ip"));
    ASSERT_EQ("192.0.2.1", tags.at("physical_host_ip"));
}

TEST_F(CacheRuntimeMetricsTest, InjectsReporterIntoServerStore) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    autil::EnvGuard service("NAVI_SCHED_CACHE_KMON_SERVICE", "navi_sched");
    const std::string biz = "cache_metrics_server_test";
    const std::string config = R"({
        "version":0,"config_path":".",
        "engine_config":{"disable_perf":true,"disable_symbol_table":true},
        "biz_config":{"cache_metrics_server_test":{
            "part_count":1,"part_ids":[0],"kernel_list":["navi_sched.cache.stream_k"],
            "resource_list":["navi_sched.cache.store_r"],
            "resource_config":[{"name":"navi_sched.cache.store_r","config":{
                "container_bytes":4096,"execution_reserve_bytes":1024,"ttl_us":1000000}}]}},
        "resource_config":[{"name":"navi.buildin.gig_client","config":{
            "init_config":{"subscribe_config":{"local":[]}}}}]
    })";
    Runtime runtime;
    runtime.start("cache_metrics_runtime_test", biz, config, 0);
    ASSERT_TRUE(runtime._metrics.live);
    // Drive KMonitor's real series recycling, then wait for the Navi timer
    // without touching the store or registering the missing series from the test.
    kmonitor::MetricsData *rates = nullptr;
    kmonitor::MetricsTestUtil::getMetricsData(runtime._metrics.live.get(), "navi_sched.cache.reclaim_qps", rates);
    ASSERT_NE(nullptr, rates);
    const auto sampleEviction = [&]() -> double {
        kmonitor::MetricsCollector collector;
        rates->Snapshot(&collector, autil::TimeUtility::currentTimeInMilliSeconds());
        for (const auto *record : collector.GetRecords().getRecords()) {
            const auto &tags = record->Tags()->GetTagsMap();
            if (tags.at("reason") == "eviction" && tags.at("record_type") == "chunk"
                && !record->Values().empty()) {
                return std::stod(record->Values().front()->Value());
            }
        }
        return -1;
    };
    for (int i = 0; i < 30; ++i) { sampleEviction(); }
    ASSERT_LT(sampleEviction(), 0);
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(12);
    double idleRate = -1;
    while (idleRate < 0 && std::chrono::steady_clock::now() < limit) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        idleRate = sampleEviction();
    }
    ASSERT_EQ(0, idleRate);
    navi::ResourceMap resources;
    ASSERT_TRUE(runtime._navi->createResource(biz, 1, 0, {StoreR::RESOURCE_ID}, resources));
    const auto found = resources.getMap().find(StoreR::RESOURCE_ID);
    ASSERT_TRUE(found != resources.getMap().end());
    const auto store = std::dynamic_pointer_cast<StoreR>(found->second);
    ASSERT_TRUE(store);
    ASSERT_TRUE(store->_metricsReporterR);
    ASSERT_EQ(runtime._metrics.live, store->_metricsReporterR->getReporter());
    kmonitor::MetricsTestUtil::checkMetricWithValue(runtime._metrics.live.get(),
        "navi_sched.cache.budget_bytes", nullptr, 3072);
    kmonitor::MetricsTestUtil::checkMetricWithValue(runtime._metrics.live.get(),
        "navi_sched.cache.remaining_bytes", nullptr, 3072);
    OperationData request;
    request.action = Action::CAPACITY;
    ASSERT_EQ(3072, store->execute(request)->availableBytes);
    const kmonitor::MetricsTags tags(std::map<std::string, std::string>{
        {"operation", std::to_string(static_cast<uint32_t>(Action::CAPACITY))}, {"status", "0"}});
    kmonitor::MetricsTestUtil::checkMetricWithFunc(runtime._metrics.live.get(),
        "navi_sched.cache.operation_latency_ms", &tags, [](double value) { EXPECT_GE(value, 0.0); });
}
} // namespace cache
} // namespace navi_sched
