#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "kmonitor/client/MetricsReporter.h"
#include "common/CallFailure.h"

namespace navi_sched {
namespace cache {
class ClientInventory;
struct CacheMetrics {
    kmonitor::MetricsReporterPtr live;
    kmonitor::MetricsReporterPtr events;
    std::shared_ptr<ClientInventory> inventory;
    bool inventoryScoped = false;
};
CacheMetrics createMetrics(const std::string &role);
void releaseClientInventory(CacheMetrics &metrics);
void refreshIdleRates(const kmonitor::MetricsReporterPtr &reporter);
void reportOperation(const kmonitor::MetricsReporterPtr &reporter, uint32_t action,
                     uint32_t status, size_t bytes, double latencyMs);
void reportCallFailure(const kmonitor::MetricsReporterPtr &reporter, uint32_t action,
                       const CallFailure &failure);
void reportClientOperation(const kmonitor::MetricsReporterPtr &reporter, uint32_t action,
                           uint32_t status, size_t bytes, double latencyMs);
void reportClientReadSuccess(const kmonitor::MetricsReporterPtr &reporter, size_t chunks, size_t bytes);
void reportClientKeys(const CacheMetrics &metrics, size_t keys, size_t bytes,
                      size_t keyBytes, bool firstWrite);
void reportRemoval(const kmonitor::MetricsReporterPtr &reporter, const std::string &reason,
                   size_t bytes, bool chunk);
void reportCapacity(const kmonitor::MetricsReporterPtr &reporter, size_t budget, size_t remaining);
void reportMigrationState(const kmonitor::MetricsReporterPtr &reporter, bool draining,
                          size_t chunks, size_t bytes);
void reportMigrationTransfer(const kmonitor::MetricsReporterPtr &reporter, const std::string &outcome,
                             size_t bytes, double latencyMs);
void reportMigrationDelete(const kmonitor::MetricsReporterPtr &reporter, bool success, double latencyMs);
} // namespace cache
} // namespace navi_sched
