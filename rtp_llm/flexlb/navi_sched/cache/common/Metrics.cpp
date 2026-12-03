#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>

#include "common/Metrics.h"
#include "autil/EnvUtil.h"
#include "kmonitor/client/KMonitor.h"
#include "kmonitor/client/KMonitorFactory.h"
#include "kmonitor/client/common/Util.h"
#include "kmonitor/client/core/MetricsConfig.h"

namespace navi_sched {
namespace cache {
namespace {
std::string setting(const char *name, const std::string &fallback = {}) {
    return autil::EnvUtil::getEnv(name, fallback);
}
void stopOwnedMetrics() { kmonitor::KMonitorFactory::Shutdown(); }

struct LatencySample {
    double milliseconds;
    bool clientEndToEnd;
};

class LatencyMetrics : public kmonitor::MetricsGroup {
public:
    bool init(kmonitor::MetricsGroupManager *manager) override {
        constexpr auto flags = kmonitor::StatisticsType::DEFAULT
            | kmonitor::StatisticsType::PERCENTILE_95 | kmonitor::StatisticsType::PERCENTILE_99;
        _client = manager->declareMutableMetrics("cache.client_operation_latency_distribution_ms",
            kmonitor::SUMMARY, kmonitor::FATAL, flags);
        _server = manager->declareMutableMetrics("cache.operation_latency_distribution_ms",
            kmonitor::SUMMARY, kmonitor::FATAL, flags);
        return _client && _server;
    }
    void report(const kmonitor::MetricsTags *tags, const LatencySample *sample) {
        auto *metric = sample->clientEndToEnd ? _client : _server;
        metric->Report(tags, sample->milliseconds);
    }
private:
    kmonitor::MutableMetric *_client = nullptr;
    kmonitor::MutableMetric *_server = nullptr;
};

// Called under the lock in createMetrics.
kmonitor::MetricsReporterPtr clientEventReporter(const std::string &service, const kmonitor::MetricsTags &tags) {
    // A short-lived writer can close before KMonitor samples its first write.
    // Let the factory own the source so its pending observations survive close.
    auto *source = kmonitor::KMonitorFactory::GetKMonitor("navi_sched.cache." + service);
    static std::map<std::string, kmonitor::MetricsTagsPtr> configuredSources;
    auto &configured = configuredSources[service];
    // KMonitor interns tags per source. This handle identifies a new factory
    // lifetime even if the allocator reuses the source's previous address.
    const auto sourceTags = source->GetMetricsTags({});
    if (configured != sourceTags) {
        source->SetServiceName(service);
        configured = sourceTags;
    }
    kmonitor::KMonitorPtr factorySource(configured, source);
    return std::make_shared<kmonitor::MetricsReporter>(factorySource, "", tags);
}

} // namespace

CacheMetrics createMetrics(const std::string &role) {
    if (!autil::EnvUtil::getEnv("NAVI_SCHED_CACHE_KMON_ENABLE", false)) { return {}; }
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    const auto service = setting("NAVI_SCHED_CACHE_KMON_SERVICE", "navi_sched");
    if (!kmonitor::KMonitorFactory::IsStarted()) {
        auto host = setting("NAVI_SCHED_CACHE_KMON_SINK_ADDRESS", setting("HIPPO_SLAVE_IP"));
        if (host.empty()) { host = kmonitor::Util::GetParentHostIPV4(); }
        if (host.empty()) { throw std::invalid_argument("cache KMonitor sink address is required"); }
        kmonitor::MetricsConfig config;
        config.set_tenant_name(setting("NAVI_SCHED_CACHE_KMON_TENANT", "default"));
        config.set_service_name(service);
        config.set_sink_address(host + ":" + setting("NAVI_SCHED_CACHE_KMON_PORT", "4141"));
        config.set_inited(true);
        if (!kmonitor::KMonitorFactory::Init(config)) {
            throw std::runtime_error("cache KMonitor initialization failed");
        }
        kmonitor::KMonitorFactory::Start();
        if (!kmonitor::KMonitorFactory::IsStarted() || std::atexit(stopOwnedMetrics) != 0) {
            kmonitor::KMonitorFactory::Shutdown();
            throw std::runtime_error("cache KMonitor startup failed");
        }
    }
    std::map<std::string, std::string> tags{{"role", role}};
    for (const auto &[env, tag] : std::map<std::string, std::string>{
            {"HIPPO_APP", "hippo_app"}, {"HIPPO_ROLE", "hippo_role"}}) {
        const auto value = setting(env.c_str());
        if (!value.empty()) { tags[tag] = value; }
    }
    // Standalone Whale containers do not always export Hippo identity envs.
    // Use KMonitor's existing host discovery, keeping container and parent
    // addresses separate. In particular, a missing POD_IP must not turn the
    // physical host into the container's identity.
    auto host = setting("POD_IP");
    if (host.empty()) { kmonitor::Util::GetHostIP(host); }
    if (!host.empty()) { tags["host_ip"] = host; tags["container_ip"] = host; }
    const auto physical = setting("HIPPO_SLAVE_IP", kmonitor::Util::GetParentHostIPV4());
    if (!physical.empty()) { tags["physical_host_ip"] = physical; }
    const auto deployment = setting("NAVI_SCHED_CACHE_DEPLOYMENT_NAME", setting("DEPLOYMENT_NAME", setting("HIPPO_ROLE")));
    if (!deployment.empty()) { tags["deployment_name"] = deployment; }
    auto live = std::make_shared<kmonitor::MetricsReporter>(service, "", kmonitor::MetricsTags(tags), "");
    auto events = role == "cache_client" ? clientEventReporter(service, live->getTags()) : live;
    // Share NaviSched's application-discovery metric. STATUS retains the tag
    // series while an idle process is running, without a new timer or thread.
    live->report(1, "role.alive", kmonitor::MetricType::STATUS, nullptr, kmonitor::MetricLevel::FATAL);
    refreshIdleRates(events);
    return {live, events};
}

void refreshIdleRates(const kmonitor::MetricsReporterPtr &reporter) {
    const auto &role = reporter->getTags().GetTagsMap().at("role");
    // Adding zero preserves events already accumulated in the current QPS interval.
    // Durations and sizes remain absent until there is an actual sample.
    for (uint32_t action : {0, 1, 2, 3, 4, 5}) {
        for (uint32_t status : {0, 1, 2, 3, 4, 100}) {
            const kmonitor::MetricsTags operationTags(std::map<std::string, std::string>{
                {"operation", std::to_string(action)}, {"status", std::to_string(status)}});
            reporter->report(0, "cache.operation_qps", kmonitor::MetricType::QPS, &operationTags, kmonitor::MetricLevel::FATAL);
            if (status == 0) {
                reporter->report(0, "cache.payload_bytes_per_second", kmonitor::MetricType::QPS, &operationTags, kmonitor::MetricLevel::FATAL);
            } else {
                reporter->report(0, "cache.failure_qps", kmonitor::MetricType::QPS, &operationTags, kmonitor::MetricLevel::FATAL);
            }
            if (role == "cache_client" && (action == 0 || action == 2 || action == 3)
                && (status == 0 || status == 1 || status == 100)) {
                reporter->report(0, "cache.client_operation_qps", kmonitor::MetricType::QPS, &operationTags, kmonitor::MetricLevel::FATAL);
                if (status == 0) {
                    reporter->report(0, "cache.client_payload_bytes_per_second", kmonitor::MetricType::QPS, &operationTags, kmonitor::MetricLevel::FATAL);
                }
            }
        }
    }
    if (role == "cache_client") {
        // SPI metadata/legacy reads are separate from public GET and wire actions.
        for (uint32_t action : {16, 17}) {
            for (uint32_t status : {0, 1, 100}) {
                const kmonitor::MetricsTags tags(std::map<std::string, std::string>{
                    {"operation", std::to_string(action)}, {"status", std::to_string(status)}});
                reporter->report(0, "cache.client_operation_qps", kmonitor::MetricType::QPS, &tags, kmonitor::MetricLevel::FATAL);
                if (status == 0) {
                    reporter->report(0, "cache.client_payload_bytes_per_second", kmonitor::MetricType::QPS, &tags, kmonitor::MetricLevel::FATAL);
                }
            }
        }
        for (const auto *name : {"cache.client_read_success_qps", "cache.client_new_key_qps"}) {
            reporter->report(0, name, kmonitor::MetricType::QPS, nullptr, kmonitor::MetricLevel::FATAL);
        }
    } else {
        for (const auto *reason : {"delete", "eviction", "quota_expired", "session_failed", "expired"}) {
            for (const auto *type : {"chunk", "metadata"}) {
                const kmonitor::MetricsTags removalTags(std::map<std::string, std::string>{{"reason", reason}, {"record_type", type}});
                reporter->report(0, "cache.reclaim_qps", kmonitor::MetricType::QPS, &removalTags, kmonitor::MetricLevel::FATAL);
                reporter->report(0, "cache.reclaimed_bytes_per_second", kmonitor::MetricType::QPS, &removalTags, kmonitor::MetricLevel::FATAL);
            }
        }
    }
}

void reportOperation(const kmonitor::MetricsReporterPtr &reporter, uint32_t action,
                     uint32_t status, size_t bytes, double latencyMs) {
    if (!reporter) { return; }
    // File enumeration and whole-request deletion share the established metadata/delete views.
    if (action == 6) { action = 1; }
    if (action == 7) { action = 3; }
    const kmonitor::MetricsTags tags(std::map<std::string, std::string>{
        {"operation", std::to_string(action)}, {"status", std::to_string(status)}});
    reporter->report(1, "cache.operation_qps", kmonitor::MetricType::QPS, &tags, kmonitor::MetricLevel::FATAL);
    reporter->report(bytes, "cache.payload_bytes_per_second", kmonitor::MetricType::QPS, &tags, kmonitor::MetricLevel::FATAL);
    reporter->report(latencyMs, "cache.operation_latency_ms", kmonitor::MetricType::GAUGE, &tags, kmonitor::MetricLevel::FATAL);
    const auto &identity = reporter->getTags().GetTagsMap();
    const auto role = identity.find("role");
    if (role != identity.end() && role->second == "cache_server") {
        // This measures the server request, including all chunks of a delete.
        // Client RPC batches and passive eviction are different operations.
        LatencySample sample{latencyMs, false};
        reporter->report<LatencyMetrics>(&tags, &sample);
    }
    if (action == 0 && status == 0) {
        reporter->report(bytes, "cache.chunk_write_bytes", kmonitor::MetricType::GAUGE, &tags, kmonitor::MetricLevel::FATAL);
    }
    if (status) {
        reporter->report(1, "cache.failure_qps", kmonitor::MetricType::QPS, &tags, kmonitor::MetricLevel::FATAL);
    }
}

void reportCallFailure(const kmonitor::MetricsReporterPtr &reporter, uint32_t action,
                       const CallFailure &failure) {
    if (!reporter) { return; }
    if (action == 6) { action = 1; }
    if (action == 7) { action = 3; }
    const auto reason = failure.reason == CallFailureReason::NONE ? CallFailureReason::UNKNOWN : failure.reason;
    const kmonitor::MetricsTags tags(std::map<std::string, std::string>{
        {"operation", std::to_string(action)}, {"status", "100"},
        {"failure_reason", callFailureReasonName(reason)}, {"navi_ec", std::to_string(failure.naviError)}});
    reporter->report(1, "cache.call_failure_qps", kmonitor::MetricType::QPS, &tags, kmonitor::MetricLevel::FATAL);
}

void reportClientOperation(const kmonitor::MetricsReporterPtr &reporter, uint32_t action,
                           uint32_t status, size_t bytes, double latencyMs) {
    if (!reporter) { return; }
    const kmonitor::MetricsTags tags(std::map<std::string, std::string>{
        {"operation", std::to_string(action)}, {"status", std::to_string(status)}});
    reporter->report(1, "cache.client_operation_qps", kmonitor::MetricType::QPS, &tags, kmonitor::MetricLevel::FATAL);
    reporter->report(latencyMs, "cache.client_operation_latency_ms", kmonitor::MetricType::GAUGE, &tags, kmonitor::MetricLevel::FATAL);
    LatencySample sample{latencyMs, true};
    reporter->report<LatencyMetrics>(&tags, &sample);
    if (status == 0) {
        reporter->report(bytes, "cache.client_payload_bytes_per_second", kmonitor::MetricType::QPS, &tags, kmonitor::MetricLevel::FATAL);
        reporter->report(bytes, "cache.client_operation_bytes", kmonitor::MetricType::GAUGE, &tags, kmonitor::MetricLevel::FATAL);
    }
}

void reportClientReadSuccess(const kmonitor::MetricsReporterPtr &reporter, size_t chunks, size_t bytes) {
    if (!reporter || !chunks || !bytes) { return; }
    reporter->report(1, "cache.client_read_success_qps", kmonitor::MetricType::QPS, nullptr, kmonitor::MetricLevel::FATAL);
    reporter->report(chunks, "cache.client_read_success_chunks", kmonitor::MetricType::GAUGE, nullptr, kmonitor::MetricLevel::FATAL);
    reporter->report(bytes, "cache.client_read_success_bytes", kmonitor::MetricType::GAUGE, nullptr, kmonitor::MetricLevel::FATAL);
}

void reportClientKeys(const CacheMetrics &metrics, size_t keys, size_t bytes,
                      size_t keyBytes, bool firstWrite) {
    if (!metrics.live) { return; }
    metrics.live->report(keys, "cache.client_written_keys", kmonitor::MetricType::STATUS, nullptr, kmonitor::MetricLevel::FATAL);
    metrics.live->report(bytes, "cache.client_written_bytes", kmonitor::MetricType::STATUS, nullptr, kmonitor::MetricLevel::FATAL);
    if (keyBytes) {
        metrics.events->report(keyBytes, "cache.client_written_key_bytes", kmonitor::MetricType::GAUGE, nullptr, kmonitor::MetricLevel::FATAL);
    }
    if (firstWrite) {
        metrics.events->report(1, "cache.client_new_key_qps", kmonitor::MetricType::QPS, nullptr, kmonitor::MetricLevel::FATAL);
    }
}

void reportRemoval(const kmonitor::MetricsReporterPtr &reporter, const std::string &reason,
                   size_t bytes, bool chunk) {
    if (!reporter) { return; }
    const kmonitor::MetricsTags tags(std::map<std::string, std::string>{
        {"reason", reason}, {"record_type", chunk ? "chunk" : "metadata"}});
    reporter->report(1, "cache.reclaim_qps", kmonitor::MetricType::QPS, &tags, kmonitor::MetricLevel::FATAL);
    reporter->report(bytes, "cache.reclaimed_bytes_per_second", kmonitor::MetricType::QPS, &tags, kmonitor::MetricLevel::FATAL);
}

void reportCapacity(const kmonitor::MetricsReporterPtr &reporter, size_t budget, size_t remaining) {
    if (!reporter) { return; }
    reporter->report(budget, "cache.budget_bytes", kmonitor::MetricType::STATUS, nullptr, kmonitor::MetricLevel::FATAL);
    reporter->report(remaining, "cache.remaining_bytes", kmonitor::MetricType::STATUS, nullptr, kmonitor::MetricLevel::FATAL);
    const size_t used = budget - std::min(budget, remaining);
    reporter->report(used, "cache.used_bytes", kmonitor::MetricType::STATUS, nullptr, kmonitor::MetricLevel::FATAL);
    reporter->report(budget ? 100.0 * used / budget : 0.0, "cache.utilization_pct", kmonitor::MetricType::STATUS, nullptr, kmonitor::MetricLevel::FATAL);
}
} // namespace cache
} // namespace navi_sched
