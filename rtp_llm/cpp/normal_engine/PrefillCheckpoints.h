#pragma once

#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"

namespace rtp_llm {

using PrefillCheckpointRound = std::vector<std::pair<GenerateStreamPtr, size_t>>;

inline PrefillCheckpointRound collectPreparedPrefillCheckpoints(const StreamGroups& groups) {
    PrefillCheckpointRound round;
    for (const auto& stream : groups.contextStreams()) {
        if (const auto end = stream->preparedPrefillCheckpointEnd()) {
            round.emplace_back(stream, *end);
        }
    }
    return round;
}

inline void completePrefillCheckpoints(const PrefillCheckpointRound& round) {
    for (const auto& [stream, end] : round) {
        stream->finishPrefillCheckpoints(end);
    }
}

}  // namespace rtp_llm
