#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "kmonitor/client/MetricsReporter.h"

namespace navi_sched {
namespace cache {
kmonitor::MetricsReporterPtr createMetrics(const std::string &role);
void reportOperation(const kmonitor::MetricsReporterPtr &reporter, uint32_t action,
                     uint32_t status, size_t bytes, double latencyMs);
void reportCapacity(const kmonitor::MetricsReporterPtr &reporter, size_t budget, size_t remaining);
} // namespace cache
} // namespace navi_sched
