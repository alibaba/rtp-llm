#include "aios/navi_sched/common/NaviSchedPrefillCompletionScope.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace navi_sched {
namespace {
struct WorkInterval {
    size_t requestIndex;
    int64_t begin;
    int64_t end;
};
} // namespace

bool NaviSchedPrefillCompletionScope::replaceFeatures(
    NaviSchedLatencyFeatures &features,
    const std::vector<NativePrefillStepRequest> &requests,
    const NaviSchedNativePPState &observation,
    const TPUPrefillPP4ForecastOutput &forecast,
    const std::vector<uint64_t> &targetRequestIds)
{
    if (targetRequestIds.empty() || features.hasExecutionGeometry() ||
        features.hasExecutionCacheSource() || features.getRunningDecodeRequestCount() ||
        features.getRunningDecodeGeneratedTokenCount() ||
        features.getRunningDecodeRemainingTokenBudget()) return false;

    auto ordered = requests;
    std::sort(ordered.begin(), ordered.end(), [](const auto &a, const auto &b) {
        return a.requestId < b.requestId;
    });
    for (size_t i = 0; i < ordered.size(); ++i) {
        const auto &q = ordered[i];
        if (!q.requestId || (i && ordered[i - 1].requestId == q.requestId) ||
            q.input.computedTokens < 0 || q.input.promptTokens <= q.input.computedTokens)
            return false;
    }
    const auto findRequest = [&](uint64_t id) {
        return std::lower_bound(ordered.begin(), ordered.end(), id,
            [](const auto &q, uint64_t key) { return q.requestId < key; });
    };
    if (targetRequestIds.size() > static_cast<size_t>(std::numeric_limits<int64_t>::max()))
        return false;
    const auto targetCount = static_cast<int64_t>(targetRequestIds.size());
    auto targets = targetRequestIds;
    std::sort(targets.begin(), targets.end());
    if (!targets.front() || std::adjacent_find(targets.begin(), targets.end()) != targets.end())
        return false;
    for (auto id : targets) {
        const auto at = findRequest(id);
        if (at == ordered.end() || at->requestId != id || at->reported) return false;
        // Observed and pending work belongs to earlier batches. Targets are new.
        if (std::any_of(observation.requests.begin(), observation.requests.end(),
                        [id](const auto &q) { return q.requestId == id; })) return false;
    }

    const auto &consumed = forecast.consumedResults;
    if (consumed.empty()) return false;
    for (size_t i = 0; i < consumed.size(); ++i) {
        const auto &q = consumed[i];
        if (q.slotOrdinal < 0 || !std::isfinite(q.timeMs) || q.timeMs < 0.0 ||
            (i && (q.slotOrdinal <= consumed[i - 1].slotOrdinal ||
                   q.timeMs < consumed[i - 1].timeMs))) return false;
    }
    std::vector<uint8_t> matched(consumed.size(), 0);
    std::vector<WorkInterval> intervals;
    intervals.reserve(ordered.size());
    int64_t steps = 0;
    const auto addStep = [&](int64_t ordinal, const auto &spans, bool required) {
        const auto at = std::lower_bound(consumed.begin(), consumed.end(), ordinal,
            [](const auto &q, int64_t key) { return q.slotOrdinal < key; });
        if (at == consumed.end() || at->slotOrdinal != ordinal) return !required;
        auto &seen = matched[static_cast<size_t>(at - consumed.begin())];
        if (seen) return false;
        seen = 1;
        if (!spans.empty()) {
            if (steps == std::numeric_limits<int64_t>::max()) return false;
            ++steps;
        }
        for (const auto &span : spans) {
            if (!span.requestId || span.computedTokens < 0 || span.scheduledTokens <= 0 ||
                span.scheduledTokens > std::numeric_limits<int64_t>::max() - span.computedTokens)
                return false;
            if (required && std::binary_search(targets.begin(), targets.end(), span.requestId))
                return false;
            const auto request = findRequest(span.requestId);
            if (request == ordered.end() || request->requestId != span.requestId) return false;
            const auto begin = std::max(span.computedTokens, request->input.computedTokens);
            const auto end = std::min(span.computedTokens + span.scheduledTokens,
                                      request->input.promptTokens);
            if (end > begin)
                intervals.push_back({static_cast<size_t>(request - ordered.begin()), begin, end});
        }
        return true;
    };
    for (const auto &result : observation.results) {
        if (result.slotOrdinal == -1) continue; // Metadata-only calls do not execute prefill.
        if (result.slotOrdinal < 0) return false;
        const auto slot = std::find_if(observation.slots.begin(), observation.slots.end(),
            [&](const auto &q) { return q.ordinal == result.slotOrdinal; });
        if (slot == observation.slots.end() || !addStep(slot->ordinal, slot->spans, true))
            return false;
    }
    if (observation.pendingDecision && !observation.pendingDecision->spans.empty()) {
        if (!observation.slots.empty() &&
            observation.slots.back().ordinal == std::numeric_limits<int64_t>::max()) return false;
        const auto ordinal = observation.slots.empty() ? 0 : observation.slots.back().ordinal + 1;
        if (!addStep(ordinal, observation.pendingDecision->spans, true)) return false;
    }
    for (const auto &dispatch : forecast.dispatches) {
        if (dispatch.real && !addStep(dispatch.ordinal, dispatch.spans, false)) return false;
    }
    if (std::any_of(matched.begin(), matched.end(), [](uint8_t seen) { return !seen; }))
        return false;

    std::sort(intervals.begin(), intervals.end(), [](const auto &a, const auto &b) {
        if (a.requestIndex != b.requestIndex) return a.requestIndex < b.requestIndex;
        if (a.begin != b.begin) return a.begin < b.begin;
        return a.end < b.end;
    });
    std::vector<int64_t> completed(ordered.size(), 0);
    size_t index = 0;
    while (index < intervals.size()) {
        const auto requestIndex = intervals[index].requestIndex;
        int64_t end = -1;
        do {
            const auto &part = intervals[index++];
            completed[requestIndex] += std::max<int64_t>(0, part.end - std::max(part.begin, end));
            end = std::max(end, part.end);
        } while (index < intervals.size() && intervals[index].requestIndex == requestIndex);
    }
    for (auto id : targets) {
        const auto at = findRequest(id);
        if (completed[static_cast<size_t>(at - ordered.begin())] !=
            at->input.promptTokens - at->input.computedTokens) return false;
    }

    NaviSchedLatencyFeatures candidate;
    for (size_t i = 0; i < ordered.size(); ++i) {
        const auto n = completed[i];
        if (!n) continue;
        const auto h = ordered[i].input.computedTokens;
        const double square = static_cast<double>(n) * n;
        const double product = static_cast<double>(h) * n;
        const bool valid = features.usesCapacitySplit()
            ? candidate.appendCapacitySplitAggregate(0, 1, h, n, square, product,
                                                       0, 0, 0, 0.0, 0.0)
            : candidate.appendAggregate(0, 1, h, n, square, product);
        if (!valid) return false;
    }
    if (candidate.getBatchSize() < targetCount ||
        !candidate.setBatchCount(steps) ||
        !candidate.appendPrecedingRequestCount(candidate.getBatchSize() - targetCount) ||
        !candidate.appendRunningElapsedTimeMs(features.getRunningElapsedTimeMs())) return false;
    features = std::move(candidate);
    return true;
}

} // namespace navi_sched
