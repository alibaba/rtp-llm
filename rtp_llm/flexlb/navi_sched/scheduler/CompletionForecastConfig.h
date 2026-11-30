#pragma once

#include "autil/legacy/jsonizable.h"
#include <cmath>
#include <string>
#include <vector>

namespace navi_sched {
// Master-only auxiliary clocks. No Agent learning or admission configuration.
struct NaviSchedCompletionForecastConfig : public autil::legacy::Jsonizable {
    void Jsonize(JsonWrapper &json) override
    {
        json.Jsonize("model_fingerprint", modelFingerprint, modelFingerprint);
        json.Jsonize("timing_parameters", timingParameters, timingParameters);
        json.Jsonize("query_parameters", queryParameters, queryParameters);
        json.Jsonize("preparation_parameters", preparationParameters, preparationParameters);
    }
    bool enabled() const
    {
        return !timingParameters.empty() || !queryParameters.empty() ||
               !preparationParameters.empty();
    }
    bool valid() const
    {
        if (!enabled()) return modelFingerprint.empty();
        if (modelFingerprint.empty() || timingParameters.size() != 9 ||
            queryParameters.size() != 5 || preparationParameters.size() != 3) return false;
        for (const auto *values : {&timingParameters, &queryParameters, &preparationParameters})
            for (double value : *values)
                if (!std::isfinite(value) || value < 0.0) return false;
        return true;
    }
    std::string modelFingerprint;
    std::vector<double> timingParameters, queryParameters, preparationParameters;
};
} // namespace navi_sched
