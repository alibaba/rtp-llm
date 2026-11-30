#include "rtp_llm/cpp/engine_base/Executor.h"

namespace rtp_llm {

std::shared_ptr<RecordedBatch> Executor::recordBatchInputs(const GptModelInputs& inputs,
                                                           const StreamGroups&   groups) const {
    auto& recorder = ExecutionRecorder::instance();
    if (!recorder.enabled() || !inputs.record_execution_id)
        return nullptr;
    if (!inputs.record_lengths)
        throw std::runtime_error("batch CPU length snapshot missing");
    const auto& lengths = *inputs.record_lengths;
    using Json          = ExecutionRecorder::Json;
    struct StreamRows {
        Json metadata;
        int  count;
    };
    // Freeze stream state before dispatch. Expand repeated beam metadata on
    // the recorder thread so sampling a wide beam does not stall inference.
    std::vector<StreamRows> snapshots;
    size_t                  slots  = 0;
    auto                    append = [&](const auto& streams, const char* phase) {
        for (const auto& stream : streams) {
            const auto request = stream->recordedRequest();
            Json       row{{"phase", std::string(phase)},
                                              {"input_len", stream->inputLength()},
                                              {"reuse_len", stream->initialReuseLength()}};
            if (request)
                row["request_id"] = "r" + std::to_string(request->id());
            if (stream->isFakeStream())
                row["is_fake"] = true;
            const int count = stream->currentBatchSize();
            snapshots.push_back({std::move(row), count});
            slots += count;
        }
    };
    append(groups.decodeStreams(), "decode");
    append(groups.contextStreams(), "prefill");
    if (slots != lengths.q_tokens.size() || slots != lengths.kv_tokens_before.size()
        || slots != static_cast<size_t>(inputs.input_lengths.numel())
        || groups.totalDecodeBatchSize() != static_cast<size_t>(inputs.sequence_lengths.numel())
        || groups.totalContextBatchSize() != static_cast<size_t>(inputs.prefix_lengths.numel()))
        throw std::runtime_error("batch snapshot slot/length count mismatch");
    // JSON numbers lose int64 precision in JavaScript and other double-based consumers.
    Json record{
        {"schema_version", 1}, {"owner_id", recorder.owner()}, {"exec_id", std::to_string(inputs.record_execution_id)}};
    auto make_rows = [snapshots = std::move(snapshots), lengths]() {
        RecordedBatch::Rows rows;
        rows.reserve(lengths.q_tokens.size());
        for (const auto& snapshot : snapshots) {
            for (int beam = 0; beam < snapshot.count; ++beam) {
                const size_t index = rows.size();
                auto&        row   = rows.emplace_back(snapshot.metadata);
                if (beam)
                    row["sequence_id"] = beam;
                if (lengths.q_tokens[index] > 0)
                    row["q_len"] = lengths.q_tokens[index];
                if (lengths.kv_tokens_before[index] >= 0)
                    row["kv_len"] = lengths.kv_tokens_before[index];
            }
        }
        return rows;
    };
    return std::make_shared<RecordedBatch>(recorder, std::move(record), slots, std::move(make_rows));
}

bool Executor::shouldRecordBatch(bool owner, bool has_request_stream, size_t total_model_batch_size) {
    return owner && has_request_stream && total_model_batch_size > 0;
}

bool Executor::sampleDecodeStep() {
    // Deterministic ratio sampling: accumulate the rate per decode step and
    // record whenever the credit crosses 1.0 (Bresenham-style). rate=1.0
    // records every step (legacy behavior), 0.0 records none, and any rate
    // keeps an exact recorded fraction over the long run with even spacing.
    record_decode_sample_credit_ += record_decode_sample_rate_;
    if (record_decode_sample_credit_ < 1.0)
        return false;
    record_decode_sample_credit_ -= 1.0;
    return true;
}

}  // namespace rtp_llm
