#pragma once

#include "aios/navi_sched/common/NativePrefillStepForecast.h"
#include "aios/navi_sched/common/TPUPrefillPP4Forecast.h"
#include "aios/navi_sched/data/NaviSchedNativePPState.h"

namespace navi_sched {

// Constructs logical work features through completion of every incoming target.
// It consumes a prediction; it never changes the engine's queue or execution.
class NaviSchedPrefillCompletionScope {
public:
    static bool replaceFeatures(
        NaviSchedLatencyFeatures &features,
        const std::vector<NativePrefillStepRequest> &requests,
        const NaviSchedNativePPState &observation,
        const TPUPrefillPP4ForecastOutput &forecast,
        const std::vector<uint64_t> &targetRequestIds);
};

} // namespace navi_sched
