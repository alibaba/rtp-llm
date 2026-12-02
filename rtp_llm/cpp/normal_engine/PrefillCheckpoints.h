#pragma once

#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"

namespace rtp_llm {

using PrefillCheckpointRound = std::vector<std::pair<GenerateStreamPtr, size_t>>;

template<class Supports>
PrefillCheckpointRound preparePrefillCheckpoints(const StreamGroups& groups, Supports supports) {
    PrefillCheckpointRound round;
    for (const auto& stream : groups.contextStreams()) {
        auto& resource = stream->streamCacheResource();
        if (stream->hasError() || !resource.hasPrefillCheckpoints())
            continue;
        if (round.empty() && !supports())
            break;
        const size_t end = stream->prefixLength() + stream->contextLength();
        resource.preparePrefillCheckpoints(end);
        round.emplace_back(stream, end);
    }
    return round;
}

inline void completePrefillCheckpoints(const PrefillCheckpointRound& round) {
    for (const auto& [stream, end] : round) {
        stream->finishPrefillCheckpoints(end);
    }
}

}  // namespace rtp_llm
