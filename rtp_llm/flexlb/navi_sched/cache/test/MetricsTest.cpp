#include <chrono>
#include <atomic>
#include <sys/wait.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unistd.h>
#include <thread>

#include "unittest/unittest.h"
#include "autil/EnvUtil.h"
#include "autil/TimeUtility.h"
#include "common/Metrics.h"
#include "graph/Runtime.h"
#include "resource/StoreR.h"
#include "kmonitor/client/KMonitorFactory.h"
#include "kmonitor/client/KMonitorWorker.h"
#include "kmonitor/client/core/MetricsSystem.h"
#include "kmonitor/client/net/BaseAgentClient.h"
#include "kmonitor/client/sink/FlumeSink.h"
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
    auto inventory = reader.events->getSubReporter("", kmonitor::MetricsTags("process_id", std::to_string(::getpid())));
    kmonitor::MetricsTestUtil::checkMetricWithValue(inventory.get(),
        "custom_cache.cache.client_written_keys", nullptr, 0);
}

namespace {
kmonitor::MetricsReporterPtr inventoryReporter(const CacheMetrics &metrics) {
    return metrics.events->getSubReporter("", kmonitor::MetricsTags("process_id", std::to_string(::getpid())));
}
void checkInventory(const CacheMetrics &metrics, const std::string &service, double keys, double bytes) {
    const auto reporter = inventoryReporter(metrics);
    kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(), service + ".cache.client_written_keys", nullptr, keys);
    kmonitor::MetricsTestUtil::checkMetricWithValue(reporter.get(), service + ".cache.client_written_bytes", nullptr, bytes);
}
} // namespace

TEST_F(CacheRuntimeMetricsTest, ClientInventoryAggregatesOwnersAndReusesOneStatusSeries) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    auto writer = createMetrics("cache_client");
    auto reader = createMetrics("cache_client");
    auto secondWriter = createMetrics("cache_client");
    reportClientKeys(writer, 2, 3072, 3072, true);
    reportClientKeys(reader, 0, 0, 0, false);
    reportClientKeys(secondWriter, 3, 4096, 4096, true);
    ASSERT_NO_FATAL_FAILURE(checkInventory(writer, "navi_sched", 5, 7168));
    releaseClientInventory(reader);
    ASSERT_NO_FATAL_FAILURE(checkInventory(writer, "navi_sched", 5, 7168));
    releaseClientInventory(writer);
    releaseClientInventory(writer);
    reportClientKeys(writer, 100, 100000, 100000, true); // Stopped token cannot revive or emit an event.
    ASSERT_NO_FATAL_FAILURE(checkInventory(secondWriter, "navi_sched", 3, 4096));
    auto oldReporter = inventoryReporter(secondWriter);
    releaseClientInventory(secondWriter);
    ASSERT_NO_FATAL_FAILURE(checkInventory(secondWriter, "navi_sched", 0, 0));
    writer = {}; reader = {}; secondWriter = {};
    auto next = createMetrics("cache_client");
    reportClientKeys(next, 4, 8192, 0, false);
    ASSERT_NO_FATAL_FAILURE(checkInventory(next, "navi_sched", 4, 8192));
    // Both reporters use the same factory source and the exact same Metric.
    ASSERT_EQ(oldReporter->_monitor, inventoryReporter(next)->_monitor);
    // Check events before the collector drains this interval's QPS/Gauge.
    kmonitor::MetricsTestUtil::checkMetricWithValue(next.events.get(),
        "navi_sched.cache.client_new_key_qps", nullptr, 2);
    kmonitor::MetricsData *keyData = nullptr;
    kmonitor::MetricsTestUtil::getMetricsData(next.events.get(), "navi_sched.cache.client_written_key_bytes", keyData);
    auto *keyMetric = dynamic_cast<kmonitor::GaugeMetric *>(keyData->metric_map_.at(next.events->getTags().Hashcode()).second);
    ASSERT_NE(nullptr, keyMetric);
    ASSERT_EQ(2u, keyMetric->calculator_.Count());
    ASSERT_EQ(7168, keyMetric->calculator_.Sum());
    kmonitor::MetricsCollector collector;
    oldReporter->_monitor->GetMetrics(&collector, {kmonitor::FATAL}, 1000);
    size_t keySamples = 0;
    for (auto *record : collector.GetRecords().getRecords()) {
        for (auto *value : record->Values()) {
            keySamples += value->Name() == "navi_sched.cache.client_written_keys";
        }
    }
    ASSERT_EQ(1u, keySamples);
    releaseClientInventory(next);
    collector.Clear();
    oldReporter->_monitor->GetMetrics(&collector, {kmonitor::FATAL}, 2000);
    size_t zeroSamples = 0;
    for (auto *record : collector.GetRecords().getRecords()) {
        for (auto *value : record->Values()) {
            if (value->Name() == "navi_sched.cache.client_written_keys") {
                ASSERT_EQ("0", value->Value()); ++zeroSamples;
            }
        }
    }
    ASSERT_EQ(1u, zeroSamples); // The factory still samples final zero after all Runtime owners stop.
}

TEST_F(CacheRuntimeMetricsTest, ClientInventoryConcurrentAbsoluteUpdatesAndStopAreIdempotent) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    auto first = createMetrics("cache_client"); auto second = createMetrics("cache_client");
    std::atomic<bool> start{false};
    std::thread a([&]() { while (!start.load()) {} for (size_t i = 0; i < 1000; ++i) reportClientKeys(first, i, i * 1024, 0, false); });
    std::thread b([&]() { while (!start.load()) {} for (size_t i = 0; i < 1000; ++i) reportClientKeys(second, 2, 2048, 0, false); });
    std::thread stop([&]() { start.store(true); for (size_t i = 0; i < 100; ++i) releaseClientInventory(first); });
    a.join(); b.join(); stop.join();
    ASSERT_NO_FATAL_FAILURE(checkInventory(second, "navi_sched", 2, 2048));
    releaseClientInventory(second);
    ASSERT_NO_FATAL_FAILURE(checkInventory(second, "navi_sched", 0, 0));
}

TEST_F(CacheRuntimeMetricsTest, ClientInventoryContextKeepsDeploymentServiceAndServerScopeSeparate) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    autil::EnvGuard deployment("NAVI_SCHED_CACHE_DEPLOYMENT_NAME", "first-deployment");
    auto first = createMetrics("cache_client"); reportClientKeys(first, 2, 2000, 0, false);
    {
        autil::EnvGuard otherDeployment("NAVI_SCHED_CACHE_DEPLOYMENT_NAME", "second-deployment");
        auto second = createMetrics("cache_client"); reportClientKeys(second, 3, 3000, 0, false);
        ASSERT_NO_FATAL_FAILURE(checkInventory(first, "navi_sched", 2, 2000));
        ASSERT_NO_FATAL_FAILURE(checkInventory(second, "navi_sched", 3, 3000));
        autil::EnvGuard otherService("NAVI_SCHED_CACHE_KMON_SERVICE", "other_inventory_service");
        auto third = createMetrics("cache_client"); reportClientKeys(third, 4, 4000, 0, false);
        ASSERT_NO_FATAL_FAILURE(checkInventory(third, "other_inventory_service", 4, 4000));
        ASSERT_NO_FATAL_FAILURE(checkInventory(second, "navi_sched", 3, 3000));
    }
    auto server = createMetrics("cache_server");
    ASSERT_FALSE(server.inventory);
    ASSERT_FALSE(server.inventoryScoped);
    ASSERT_EQ(0u, first.live->getTags().GetTagsMap().count("process_id"));
    ASSERT_EQ(std::to_string(::getpid()), first.events->getTags().GetTagsMap().at("process_id"));
    ASSERT_EQ(0u, server.events->getTags().GetTagsMap().count("process_id"));
}

TEST_F(CacheRuntimeMetricsTest, ClientEventsShareOneProcessSourceAndCountEachCallOnce) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    auto first = createMetrics("cache_client"), second = createMetrics("cache_client");
    ASSERT_EQ(first.events->_monitor, second.events->_monitor);
    ASSERT_EQ(first.events->getTags().Hashcode(), second.events->getTags().Hashcode());
    ASSERT_EQ(std::to_string(::getpid()), first.events->getTags().GetTagsMap().at("process_id"));
    ASSERT_EQ(0u, first.live->getTags().GetTagsMap().count("process_id"));
    reportClientOperation(first.events, 0, 0, 1024, 1);
    reportClientOperation(second.events, 0, 0, 2048, 1);
    reportClientKeys(first, 1, 1024, 1024, true);
    reportClientKeys(second, 1, 2048, 2048, true);
    const kmonitor::MetricsTags operation(std::map<std::string, std::string>{{"operation", "0"}, {"status", "0"}});
    kmonitor::MetricsTestUtil::checkMetricWithValue(first.events.get(),
        "navi_sched.cache.client_operation_qps", &operation, 2);
    kmonitor::MetricsTestUtil::checkMetricWithValue(first.events.get(),
        "navi_sched.cache.client_payload_bytes_per_second", &operation, 3072);
    kmonitor::MetricsTestUtil::checkMetricWithValue(first.events.get(),
        "navi_sched.cache.client_new_key_qps", nullptr, 2);
    kmonitor::MetricsData *keyData = nullptr;
    kmonitor::MetricsTestUtil::getMetricsData(first.events.get(), "navi_sched.cache.client_written_key_bytes", keyData);
    auto *sample = dynamic_cast<kmonitor::GaugeMetric *>(keyData->metric_map_.at(first.events->getTags().Hashcode()).second);
    ASSERT_NE(nullptr, sample); ASSERT_EQ(2u, sample->calculator_.Count()); ASSERT_EQ(3072, sample->calculator_.Sum());
}

TEST_F(CacheRuntimeMetricsTest, RuntimeStopReleasesInventoryWhileRuntimeObjectRemainsAlive) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    Runtime runtime;
    runtime._metrics = createMetrics("cache_client");
    reportClientKeys(runtime._metrics, 1, 4096, 0, false);
    runtime.stop(); runtime.stop();
    ASSERT_NO_FATAL_FAILURE(checkInventory(runtime._metrics, "navi_sched", 0, 0));
    runtime.reportClientKeys(9, 9000, 0, false);
    ASSERT_NO_FATAL_FAILURE(checkInventory(runtime._metrics, "navi_sched", 0, 0));
}

TEST_F(CacheRuntimeMetricsTest, InventoryTokensFromPreviousFactoryCannotPublishAfterRestart) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    auto old = createMetrics("cache_client");
    reportClientKeys(old, 2, 2000, 0, false);
    // Dispose baseline private reporters while their factory is still alive.
    // Only the candidate's factory-owned inventory token crosses the restart.
    old.live.reset(); old.events.reset();
    kmonitor::KMonitorFactory::Shutdown();
    kmonitor::MetricsConfig config;
    config.set_tenant_name("default"); config.set_service_name("navi_sched");
    config.set_sink_address("127.0.0.1:4141"); config.set_manually_mode(true); config.set_inited(true);
    ASSERT_TRUE(kmonitor::KMonitorFactory::Init(config)); kmonitor::KMonitorFactory::Start();
    auto fresh = createMetrics("cache_client"); reportClientKeys(fresh, 4, 4000, 0, false);
    old.live = fresh.live; old.events = fresh.events;
    reportClientKeys(old, 99, 99000, 99000, true);
    releaseClientInventory(old);
    ASSERT_NO_FATAL_FAILURE(checkInventory(fresh, "navi_sched", 4, 4000));
    kmonitor::MetricsTestUtil::checkMetricWithValue(fresh.events.get(),
        "navi_sched.cache.client_new_key_qps", nullptr, 0);
}

TEST_F(CacheRuntimeMetricsTest, InheritedInventoryTokenCannotUpdateOrReleaseParentContribution) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    auto parent = createMetrics("cache_client"); reportClientKeys(parent, 3, 3000, 0, false);
    const auto pid = ::fork(); ASSERT_GE(pid, 0);
    if (pid == 0) {
        try { reportClientKeys(parent, 0, 0, 0, false); ::_exit(1); }
        catch (const std::logic_error &) { releaseClientInventory(parent); ::_exit(0); }
        catch (...) { ::_exit(2); }
    }
    int status = 0; ASSERT_EQ(pid, ::waitpid(pid, &status, 0));
    ASSERT_TRUE(WIFEXITED(status)); ASSERT_EQ(0, WEXITSTATUS(status));
    ASSERT_NO_FATAL_FAILURE(checkInventory(parent, "navi_sched", 3, 3000));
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

TEST_F(CacheRuntimeMetricsTest, ClientRootReporterAndPeriodicRefreshUseOnlyPIDEvents) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    autil::EnvGuard service("NAVI_SCHED_CACHE_KMON_SERVICE", "navi_sched");
    const std::string biz = "navi_sched.cache.client";
    const std::string config = R"({"version":0,"config_path":".",
        "engine_config":{"disable_perf":true,"disable_symbol_table":true},
        "biz_config":{"navi_sched.cache.client":{"part_count":1,"part_ids":[0],
            "kernel_list":["navi_sched.cache.channel_manager_k","navi_sched.cache.channel_dispatch_k",
                           "navi_sched.cache.channel_source_k","navi_sched.cache.channel_sink_k"]}},
        "resource_config":[{"name":"navi.buildin.gig_client","config":{
            "init_config":{"subscribe_config":{"local":[]}}}}]})";
    Runtime runtime;
    runtime.start("client_metrics_root_scope_test", biz, config, 0);
    navi::ResourceMap resources;
    ASSERT_TRUE(runtime._navi->createResource(biz, 1, 0, {kmonitor::MetricsReporterR::RESOURCE_ID}, resources));
    const auto found = resources.getMap().find(kmonitor::MetricsReporterR::RESOURCE_ID);
    ASSERT_TRUE(found != resources.getMap().end());
    const auto resource = std::dynamic_pointer_cast<kmonitor::MetricsReporterR>(found->second);
    ASSERT_TRUE(resource);
    ASSERT_EQ(runtime._metrics.events, resource->getReporter());
    ASSERT_NE(runtime._metrics.live, resource->getReporter());
    ASSERT_EQ(std::to_string(::getpid()), resource->getReporter()->getTags().GetTagsMap().at("process_id"));
    ASSERT_EQ(0u, runtime._metrics.live->getTags().GetTagsMap().count("process_id"));
    const std::string rateName = "navi_sched.cache.client_operation_qps";
    auto liveHasRate = [&]() {
        auto *manager = runtime._metrics.live->_monitor->manager_;
        auto &map = manager->sharded_metrics_[manager->GetShardId(rateName)];
        autil::ScopedLock lock(map.metric_mutex_);
        return map.metric_data_map_.find(rateName) != map.metric_data_map_.end();
    };
    ASSERT_FALSE(liveHasRate());
    kmonitor::MetricsData *rates = nullptr;
    kmonitor::MetricsTestUtil::getMetricsData(runtime._metrics.events.get(), rateName, rates);
    ASSERT_NE(nullptr, rates);
    auto sampleWrite = [&]() -> double {
        kmonitor::MetricsCollector collector;
        rates->Snapshot(&collector, autil::TimeUtility::currentTimeInMilliSeconds());
        for (const auto *record : collector.GetRecords().getRecords()) {
            const auto &tags = record->Tags()->GetTagsMap();
            if (tags.at("operation") == "0" && tags.at("status") == "0" && !record->Values().empty()) {
                EXPECT_EQ(std::to_string(::getpid()), tags.at("process_id"));
                return std::stod(record->Values().front()->Value());
            }
        }
        return -1;
    };
    // Remove the real SDK's idle series, then require the actual Navi timer to
    // restore it without test-side report/refresh calls or a replacement resource.
    for (int i = 0; i < 30; ++i) { sampleWrite(); }
    ASSERT_LT(sampleWrite(), 0);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(12);
    double restored = -1;
    while (restored < 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        restored = sampleWrite();
    }
    ASSERT_EQ(0, restored);
    ASSERT_FALSE(liveHasRate()) << "client timer created a second unscoped zero-rate source";
    runtime.stop();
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

namespace navi_sched {
namespace cache {
namespace {
class ExitCaptureSink : public kmonitor::Sink {
public:
    explicit ExitCaptureSink(const std::string &path) : Sink("FlumeSink"), _output(path) {}
    bool Init() override { return _output.good(); }
    void PutMetrics(kmonitor::MetricsRecord *record) override {
        for (const auto &value : record->Values()) {
            _output << value->Name() << '\t' << value->Value() << '\t'
                    << (record->Tags() ? record->Tags()->ToString() : "") << '\n';
        }
    }
    void Flush() override { _output.flush(); ++flushes; }
    size_t flushes = 0;
private:
    std::ofstream _output;
};

// Exercise the production FlumeSink formatter rather than inspecting its input
// records. The downstream check deliberately retains only integer seconds.
class WireCaptureAgent : public kmonitor::BaseAgentClient {
public:
    explicit WireCaptureAgent(const std::string &path) : _output(path) {}
    bool AppendBatch(const kmonitor::BatchFlumeEventPtr &events) override {
        for (const auto *event : *events->Get()) { _output << event->GetBody() << '\n'; }
        _output.flush();
        return _output.good();
    }
    bool Started() const override { return true; }
    bool Init() override { return _output.good(); }
    void Close() override {}
    bool ReConnect() override { return true; }
private:
    std::ofstream _output;
};

class SummaryCaptureAgent : public kmonitor::BaseAgentClient {
public:
    struct Event { std::string body; std::map<std::string, std::string> headers; };
    bool AppendBatch(const kmonitor::BatchFlumeEventPtr &events) override {
        for (const auto *event : *events->Get()) { captured.push_back({event->GetBody(), event->GetHeader()}); }
        return true;
    }
    bool Started() const override { return true; }
    bool Init() override { return true; }
    void Close() override {}
    bool ReConnect() override { return true; }
    std::vector<Event> captured;
};

struct SketchCounts : public autil::legacy::Jsonizable {
    void Jsonize(JsonWrapper &json) override {
        json.Jsonize("counts", counts);
        json.Jsonize("zeroCount", zeros);
    }
    int64_t total() const {
        int64_t value = zeros;
        for (const auto count : counts) { value += count; }
        return value;
    }
    std::vector<int64_t> counts;
    int64_t zeros = 0;
};
}

TEST_F(CacheRuntimeMetricsTest, InternalReadIdleRatesAreClientOnlyAndHaveNoFakeSamples) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    auto client = createMetrics("cache_client");
    auto server = createMetrics("cache_server");
    auto *worker = kmonitor::KMonitorFactory::GetWorker();
    auto *agent = new SummaryCaptureAgent;
    auto sink = std::make_shared<kmonitor::FlumeSink>("default", agent);
    ASSERT_TRUE(sink->Init());
    worker->AddSink(sink);
    auto records = worker->getMetricsSystem()->SampleMetrics(
        {kmonitor::FATAL}, autil::TimeUtility::currentTimeInMilliSeconds());
    worker->getMetricsSystem()->PublishMetrics(records);
    for (uint32_t action : {16, 17}) {
        for (uint32_t status : {0, 1, 100}) {
            bool found = false;
            for (const auto &event : agent->captured) {
                if (event.body.find("operation=" + std::to_string(action)) == std::string::npos) { continue; }
                ASSERT_EQ(std::string::npos, event.body.find("role=cache_server"));
                ASSERT_EQ(std::string::npos, event.body.find("latency"));
                ASSERT_EQ(std::string::npos, event.body.find("client_operation_bytes"));
                if (event.body.find("status=" + std::to_string(status)) == std::string::npos) { continue; }
                std::istringstream fields(event.body);
                std::string name;
                int64_t timestamp;
                double value;
                fields >> name >> timestamp >> value;
                ASSERT_DOUBLE_EQ(0, value);
                if (name == "navi_sched.cache.client_operation_qps") { found = true; }
            }
            ASSERT_TRUE(found) << action << "/" << status;
        }
        const kmonitor::MetricsTags tags(std::map<std::string, std::string>{
            {"operation", std::to_string(action)}, {"status", "0"}});
        reportClientOperation(client.events, action, 0, 1234, 7.5);
        refreshIdleRates(client.events);
        kmonitor::MetricsTestUtil::checkMetricWithValue(client.events.get(),
            "navi_sched.cache.client_operation_qps", &tags, 1);
        kmonitor::MetricsTestUtil::checkMetricWithValue(client.events.get(),
            "navi_sched.cache.client_payload_bytes_per_second", &tags, 1234);
        kmonitor::MetricsTestUtil::checkMetricWithValue(client.events.get(),
            "navi_sched.cache.client_operation_latency_ms", &tags, 7.5);
    }
}

TEST_F(CacheRuntimeMetricsTest, LatencyDistributionsHaveExplicitQuantilesAndRealFlumeWire) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    autil::EnvGuard service("NAVI_SCHED_CACHE_KMON_SERVICE", "navi_sched");
    auto client = createMetrics("cache_client");
    auto server = createMetrics("cache_server");
    auto *worker = kmonitor::KMonitorFactory::GetWorker();
    auto *agent = new SummaryCaptureAgent;
    auto sink = std::make_shared<kmonitor::FlumeSink>("default", agent);
    ASSERT_TRUE(sink->Init());
    worker->AddSink(sink);
    for (uint32_t action : {0, 2, 3}) {
        for (size_t i = 1; i <= 50; ++i) {
            reportClientOperation(client.events, action, 0, 1024, i);
            reportOperation(server.live, action, 0, 1024, 2 * i);
        }
    }
    // Client per-RPC batches must not silently become server request samples.
    reportOperation(client.events, 2, 0, 1024, 99999);
    kmonitor::MetricsData *data = nullptr;
    kmonitor::MetricsTestUtil::getMetricsData(client.events.get(),
        "navi_sched.cache.client_operation_latency_distribution_ms", data);
    ASSERT_NE(nullptr, data);
    ASSERT_EQ(kmonitor::SUMMARY, data->type_);
    ASSERT_EQ(kmonitor::FATAL, data->level_);
    ASSERT_EQ(99, data->flag_);
    const auto snapshot = [&]() {
        auto records = worker->getMetricsSystem()->SampleMetrics({kmonitor::FATAL},
            autil::TimeUtility::currentTimeInMilliSeconds());
        worker->getMetricsSystem()->PublishMetrics(records);
    };
    snapshot();
    const auto values = [&](const std::string &metric, const std::string &role, uint32_t action) {
        std::vector<std::string> result;
        for (const auto &event : agent->captured) {
            std::istringstream fields(event.body);
            std::string name, value;
            int64_t timestamp;
            fields >> name >> timestamp >> value;
            if (name == "navi_sched.cache." + metric && event.body.find("role=" + role) != std::string::npos
                && event.body.find("operation=" + std::to_string(action)) != std::string::npos) {
                result.push_back(value);
                if (metric.find(".summary") != std::string::npos) {
                    EXPECT_EQ("ddsketch", event.headers.at("format"));
                }
            }
        }
        return result;
    };
    for (uint32_t action : {0, 2, 3}) {
        for (bool isClient : {false, true}) {
            const auto base = isClient ? "client_operation_latency_distribution_ms" : "operation_latency_distribution_ms";
            const auto role = isClient ? "cache_client" : "cache_server";
            const auto p95 = values(std::string(base) + ".p95", role, action);
            const auto p99 = values(std::string(base) + ".p99", role, action);
            ASSERT_EQ(1, p95.size());
            ASSERT_EQ(1, p99.size());
            ASSERT_NEAR(isClient ? 48.45 : 96.9, std::stod(p95[0]), 0.000001);
            ASSERT_DOUBLE_EQ(isClient ? 50 : 100, std::stod(p99[0]));
            const auto encoded = values(std::string(base) + ".summary", role, action);
            ASSERT_EQ(1, encoded.size());
            SketchCounts sketch;
            autil::legacy::FromJsonString(sketch, encoded[0]);
            ASSERT_EQ(50, sketch.total());
        }
    }
    ASSERT_TRUE(values("operation_latency_distribution_ms.p99", "cache_client", 2).empty());
    ASSERT_FALSE(values("client_operation_latency_ms", "cache_client", 0).empty());
    agent->captured.clear();
    for (size_t i = 1; i <= 1000; ++i) { reportClientOperation(client.events, 2, 0, 1024, i); }
    snapshot();
    const auto p95 = values("client_operation_latency_distribution_ms.p95", "cache_client", 2);
    const auto p99 = values("client_operation_latency_distribution_ms.p99", "cache_client", 2);
    ASSERT_EQ(1, p95.size());
    ASSERT_EQ(1, p99.size());
    ASSERT_NEAR(950, std::stod(p95[0]), 10);
    ASSERT_NEAR(990, std::stod(p99[0]), 10);
    const auto encoded = values("client_operation_latency_distribution_ms.summary", "cache_client", 2);
    ASSERT_EQ(1, encoded.size());
    SketchCounts sketch;
    autil::legacy::FromJsonString(sketch, encoded[0]);
    ASSERT_EQ(1000, sketch.total());
    agent->captured.clear();
    snapshot();
    ASSERT_TRUE(values("client_operation_latency_distribution_ms.p99", "cache_client", 2).empty());
}

TEST_F(CacheRuntimeMetricsTest, BoundedLatencyReportingHotPathComparison) {
    autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
    auto client = createMetrics("cache_client");
    const auto gaugeOnly = [&](double latency) {
        const kmonitor::MetricsTags tags(std::map<std::string, std::string>{{"operation", "2"}, {"status", "0"}});
        client.events->report(1, "cache.client_operation_qps", kmonitor::QPS, &tags, kmonitor::FATAL);
        client.events->report(latency, "cache.client_operation_latency_ms", kmonitor::GAUGE, &tags, kmonitor::FATAL);
        client.events->report(65536, "cache.client_payload_bytes_per_second", kmonitor::QPS, &tags, kmonitor::FATAL);
        client.events->report(65536, "cache.client_operation_bytes", kmonitor::GAUGE, &tags, kmonitor::FATAL);
    };
    for (size_t i = 0; i < 1000; ++i) { gaugeOnly(1); reportClientOperation(client.events, 2, 0, 65536, 1); }
    const size_t iterations = 100000;
    std::vector<double> gauge, summary;
    const auto measure = [&](bool withSummary) {
        const auto begin = std::chrono::steady_clock::now();
        for (size_t i = 0; i < iterations; ++i) {
            const auto latency = 1.0 + (i % 2000) * 0.05;
            if (withSummary) { reportClientOperation(client.events, 2, 0, 65536, latency); }
            else { gaugeOnly(latency); }
        }
        return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - begin).count() / iterations;
    };
    for (size_t round = 0; round < 3; ++round) { gauge.push_back(measure(false)); summary.push_back(measure(true)); }
    std::sort(gauge.begin(), gauge.end());
    std::sort(summary.begin(), summary.end());
    std::cout << "LATENCY_METRICS_BENCHMARK={\"iterations_per_round\":" << iterations
        << ",\"rounds\":3,\"gauge_only_ns_per_operation\":" << gauge[1]
        << ",\"gauge_plus_summary_ns_per_operation\":" << summary[1]
        << ",\"ratio\":" << summary[1] / gauge[1] << "}" << std::endl;
}

TEST(CacheMetricsExitDeathTest, FlumeWireKeepsPublishedAndFinalSamplesAtSecondPrecision) {
    std::string output = autil::EnvUtil::getEnv("TEST_TMPDIR", autil::EnvUtil::getEnv("GET_TEMP_DATA_PATH", "."))
        + "/navi-cache-exit-wire-XXXXXX";
    const int fd = mkstemp(output.data());
    ASSERT_GE(fd, 0);
    close(fd);
    const auto child = [&]() {
        kmonitor::KMonitorFactory::Shutdown();
        autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
        autil::EnvGuard address("NAVI_SCHED_CACHE_KMON_SINK_ADDRESS", "127.0.0.1");
        autil::EnvGuard service("NAVI_SCHED_CACHE_KMON_SERVICE", "wire_cache");
        auto metrics = createMetrics("cache_client");
        auto *worker = kmonitor::KMonitorFactory::GetWorker();
        auto *system = worker->getMetricsSystem();
        system->timer_thread_ptr_->stop();
        system->send_thread_ptr_->stop();
        auto sink = std::make_shared<kmonitor::FlumeSink>("default", new WireCaptureAgent(output));
        if (!sink->Init()) { std::_Exit(91); }
        worker->AddSink(sink);
        system->SetRandomTime(0);
        // Test-only alignment gives a large deterministic margin within one
        // real second. Production shutdown has no wait or clock override.
        const auto fraction = autil::TimeUtility::currentTime() % 1000000;
        if (fraction > 250000) {
            std::this_thread::sleep_for(std::chrono::microseconds(1100000 - fraction));
        }
        reportClientOperation(metrics.events, 2, 0, 335544320, 1.25);
        reportClientReadSuccess(metrics.events, 645, 335544320);
        const auto now = autil::TimeUtility::currentTime();
        system->OnTimerEvent(now);
        system->SendEvent(now); // already delivered; shutdown cannot unsend it
        reportClientOperation(metrics.events, 2, 0, 289, 2.5);
        reportClientReadSuccess(metrics.events, 1, 289);
        metrics = {};
        std::exit(0);
    };
    ASSERT_EXIT(child(), ::testing::ExitedWithCode(0), "");
    std::ifstream input(output);
    std::map<std::string, std::map<int64_t, std::string>> seconds;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream record(line);
        std::string metric, value;
        int64_t milliseconds;
        record >> metric >> milliseconds >> value;
        if (metric.find("read_success") != std::string::npos
            || (metric.find("client_payload_bytes_per_second") != std::string::npos
                && line.find("operation=2") != std::string::npos && line.find("status=0") != std::string::npos)) {
            seconds[metric][milliseconds / 1000] = value; // ingestion last-write behavior
        }
    }
    unlink(output.c_str());
    const auto gaugeTotals = [&](const std::string &metric) {
        double sum = 0, count = 0;
        for (const auto &[second, value] : seconds.at("wire_cache.cache." + metric)) {
            std::istringstream fields(value);
            std::string field;
            std::vector<double> statistics;
            while (std::getline(fields, field, '_')) { statistics.push_back(std::stod(field)); }
            if (statistics.size() != 5) { return std::make_pair(-1.0, -1.0); }
            sum += statistics[1];
            count += statistics[4];
        }
        return std::make_pair(sum, count);
    };
    ASSERT_EQ(std::make_pair(335544609.0, 2.0), gaugeTotals("client_read_success_bytes"));
    ASSERT_EQ(std::make_pair(646.0, 2.0), gaugeTotals("client_read_success_chunks"));
    double readCount = 0, readBytes = 0;
    for (const auto &[second, value] : seconds["wire_cache.cache.client_read_success_qps"]) {
        readCount += std::stod(value);
    }
    for (const auto &[second, value] : seconds["wire_cache.cache.client_payload_bytes_per_second"]) {
        readBytes += std::stod(value);
    }
    ASSERT_DOUBLE_EQ(2, readCount);
    ASSERT_DOUBLE_EQ(335544609, readBytes);
    for (const auto &[metric, points] : seconds) {
        for (const auto &[second, value] : points) {
            ASSERT_LE(second, autil::TimeUtility::currentTime() / 1000000 + 1);
        }
    }
}

TEST(CacheMetricsExitDeathTest, NormalExitDeliversQueuedSamplesAndClosedClientFinalReadDelete) {
    std::string output = autil::EnvUtil::getEnv("TEST_TMPDIR", autil::EnvUtil::getEnv("GET_TEMP_DATA_PATH", "."))
        + "/navi-cache-exit-metrics-XXXXXX";
    const int fd = mkstemp(output.data());
    ASSERT_GE(fd, 0);
    close(fd);
    const auto child = [&]() {
        kmonitor::KMonitorFactory::Shutdown();
        autil::EnvGuard enabled("NAVI_SCHED_CACHE_KMON_ENABLE", "true");
        autil::EnvGuard address("NAVI_SCHED_CACHE_KMON_SINK_ADDRESS", "127.0.0.1");
        autil::EnvGuard service("NAVI_SCHED_CACHE_KMON_SERVICE", "exit_cache");
        auto metrics = createMetrics("cache_client");
        auto *worker = kmonitor::KMonitorFactory::GetWorker();
        auto *system = worker->getMetricsSystem();
        // Freeze only the SDK's existing timers so neither sampling nor random
        // publication delay can make the exit regression pass by luck.
        system->timer_thread_ptr_->stop();
        system->send_thread_ptr_->stop();
        auto sink = std::make_shared<ExitCaptureSink>(output);
        worker->AddSink(sink);
        const auto levels = kmonitor::MetricLevelManager::GetLevel(0);
        const auto now = autil::TimeUtility::currentTime();
        for (size_t sample = 0; sample < 64; ++sample) {
            reportClientOperation(metrics.events, 0, 0, 1024 + sample, 1.0);
            system->DoSnapshot(levels, now + sample * 1000);
        }
        if (system->publish_queue_.size() != 64) { std::_Exit(91); }
        reportClientOperation(metrics.events, 2, 0, 335544320, 27.25);
        reportClientReadSuccess(metrics.events, 128, 335544320);
        reportClientOperation(metrics.events, 3, 0, 335544320, 33.75);
        // Destroy the client, then use the same real atexit callback registered
        // by createMetrics. No explicit snapshot, flush, shutdown or sleep.
        metrics = {};
        std::exit(0);
    };
    ASSERT_EXIT(child(), ::testing::ExitedWithCode(0), "");
    std::ifstream input(output);
    const std::string captured((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    unlink(output.c_str());
    for (size_t sample = 0; sample < 64; ++sample) {
        ASSERT_NE(std::string::npos, captured.find("\t" + std::to_string(1024 + sample) + "\t"))
            << "already sampled write vanished at exit: " << sample;
    }
    const auto hasSample = [&](const std::string &metric, double expected) {
        std::istringstream rows(captured);
        std::string row;
        while (std::getline(rows, row)) {
            const auto value = row.find('\t');
            if (value != std::string::npos && row.substr(0, value).find(metric) != std::string::npos
                && std::abs(std::stod(row.substr(value + 1)) - expected) <= 0.001) { return true; }
        }
        return false;
    };
    ASSERT_TRUE(hasSample("cache.client_read_success_bytes", 335544320)) << captured;
    ASSERT_TRUE(hasSample("cache.client_read_success_chunks", 128)) << captured;
    ASSERT_TRUE(hasSample("cache.client_operation_latency_ms", 33.75)) << captured;
    ASSERT_NE(std::string::npos, captured.find("operation=3"));
}

TEST(CacheMetricsShutdownTest, StopIsIdempotentAndANewFactoryLifetimeStillFlushes) {
    std::string output = autil::EnvUtil::getEnv("TEST_TMPDIR", autil::EnvUtil::getEnv("GET_TEMP_DATA_PATH", "."))
        + "/navi-cache-stop-metrics-XXXXXX";
    const int fd = mkstemp(output.data());
    ASSERT_GE(fd, 0);
    close(fd);
    for (size_t lifetime = 0; lifetime < 2; ++lifetime) {
        kmonitor::KMonitorFactory::Shutdown();
        kmonitor::MetricsConfig config;
        config.set_tenant_name("default");
        config.set_service_name("shutdown_cache");
        config.set_sink_address("127.0.0.1:4141");
        config.set_manually_mode(true);
        config.set_inited(true);
        ASSERT_TRUE(kmonitor::KMonitorFactory::Init(config));
        kmonitor::KMonitorFactory::Start();
        auto *worker = kmonitor::KMonitorFactory::GetWorker();
        auto *system = worker->getMetricsSystem();
        auto sink = std::make_shared<ExitCaptureSink>(output);
        worker->AddSink(sink);
        {
            auto metrics = std::make_shared<kmonitor::MetricsReporter>("", kmonitor::MetricsTags());
            reportClientReadSuccess(metrics, 3, 4096);
            system->Stop();
            ASSERT_EQ(1, sink->flushes);
            ASSERT_TRUE(system->publish_queue_.empty());
            const auto firstFinalTimestamp = system->last_trigger_;
            system->Stop();
            ASSERT_EQ(1, sink->flushes);
            // Restart the same MetricsSystem, not just a new factory object.
            system->Init(&config);
            worker->AddSink(sink);
            reportClientReadSuccess(metrics, 4, 8192);
            system->Stop();
            ASSERT_EQ(2, sink->flushes);
            ASSERT_GE(system->last_trigger_, firstFinalTimestamp);
            system->Stop();
            ASSERT_EQ(2, sink->flushes);
        }
        kmonitor::KMonitorFactory::Shutdown();
        ASSERT_EQ(2, sink->flushes);
    }
    unlink(output.c_str());
    kmonitor::MetricsSystem neverStarted;
    neverStarted.Stop();
    ASSERT_FALSE(neverStarted.Started());
}
} // namespace cache
} // namespace navi_sched
