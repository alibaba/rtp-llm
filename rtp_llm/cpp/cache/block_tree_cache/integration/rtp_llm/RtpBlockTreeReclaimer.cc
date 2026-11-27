#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeReclaimer.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <optional>

#include "rtp_llm/cpp/model_rpc/BroadcastManager.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace {
void encodeCompletionKey(const TransferCompletionKey& key, TransferCompletionKeyPB& wire) {
    wire.set_trace_id(key.trace_id);
    switch (key.legacy_wire_field) {
        case TransferCompletionKey::LegacyWireField::TRANSFER_TRACE_ID:
            wire.set_transfer_trace_id(std::stoull(key.trace_id));
            break;
        case TransferCompletionKey::LegacyWireField::KVCM_TRACE_ID:
            wire.set_kvcm_trace_id(key.trace_id);
            break;
        case TransferCompletionKey::LegacyWireField::NONE:
            wire.clear_trace();
            break;
    }
}

std::string decodeCompletionTraceId(const TransferCompletionKeyPB& wire) {
    std::string legacy_id;
    switch (wire.trace_case()) {
        case TransferCompletionKeyPB::kTransferTraceId:
            if (wire.transfer_trace_id() == 0)
                return {};
            legacy_id = std::to_string(wire.transfer_trace_id());
            break;
        case TransferCompletionKeyPB::kKvcmTraceId:
            legacy_id = wire.kvcm_trace_id();
            break;
        default:
            return wire.trace_id();
    }
    if (!wire.trace_id().empty() && wire.trace_id() != legacy_id)
        return {};
    return legacy_id;
}

auto callWorkers(BroadcastManager& manager, const std::vector<size_t>& workers, const FunctionRequestPB& request,
                 std::chrono::steady_clock::time_point deadline, const char* operation) {
    using namespace std::chrono;
    const auto remaining = [&] { return ceil<milliseconds>(deadline - steady_clock::now()).count(); };
    const auto timeout_ms = remaining();
    using Result = std::shared_ptr<BroadcastResult<FunctionRequestPB, FunctionResponsePB>>;
    if (timeout_ms <= 0)
        return Result{};
    const auto rpc_deadline = system_clock::now() + milliseconds(timeout_ms);
    auto rpc = manager.broadcastToRanks<FunctionRequestPB, FunctionResponsePB>(
        workers, request, static_cast<int>(timeout_ms),
        [rpc_deadline](const auto& stub, const auto& context, const auto& message, auto* queue) {
            context->set_deadline(rpc_deadline);
            return stub->AsyncExecuteFunction(context.get(), message, queue);
        }, std::nullopt, operation);
    const auto wait_ms = remaining();
    if (rpc && !rpc->done() && wait_ms > 0)
        rpc->waitDone(static_cast<int>(wait_ms), false);
    return rpc;
}

}

class BlockTreeReclaimer::RtpWorkers final: public RemoteWorkers {
public:
    RtpWorkers(BlockTreeReclaimer& owner, std::shared_ptr<BroadcastManager> broadcast):
        owner_(owner), broadcast_(std::move(broadcast)) {}
    size_t rankCount() const override {
        return broadcast_->workerNum();
    }
    void query(const std::vector<size_t>& workers, const TransferCompletionKey* traces,
               size_t count, Clock::time_point deadline) override;
    std::vector<bool> forget(const std::vector<TransferCompletionKey>& traces,
                             bool forced, Clock::time_point deadline) override;

private:
    BlockTreeReclaimer& owner_;
    std::shared_ptr<BroadcastManager> broadcast_;
};

void BlockTreeReclaimer::configure(int rank, int64_t interval, int64_t timeout, int64_t force_timeout,
                                   std::shared_ptr<BroadcastManager> broadcast) {
    configureLocal(interval, timeout, force_timeout);
    rank_ = rank;
    if (broadcast)
        remote_workers_ = std::make_unique<RtpWorkers>(*this, std::move(broadcast));
}

void BlockTreeReclaimer::RtpWorkers::query(const std::vector<size_t>& workers, const TransferCompletionKey* traces,
                                      size_t count, Clock::time_point deadline) {
    FunctionRequestPB request;
    for (size_t j = 0; j < count; ++j)
        encodeCompletionKey(traces[j], *request.mutable_completion_query()->add_keys());
    auto rpc = callWorkers(*broadcast_, workers, request, deadline, "completion_query");
    if (!rpc)
        return;
    for (size_t i = 0; i < workers.size(); ++i) {
        auto reply = rpc->responseIfSucceeded(i, deadline);
        if (!reply || !reply->has_completion_query())
            continue;
        const auto& response = reply->completion_query();
        const auto& entries = response.entries();
        if (response.worker_case() != TransferCompletionQueryResponsePB::kRank || response.rank() != workers[i]
            || static_cast<size_t>(entries.size()) > count
            || !std::equal(entries.begin(), entries.end(), traces, [](const auto& entry, const auto& trace) {
                   return decodeCompletionTraceId(entry.key()) == trace.trace_id;
               }))
            continue;
        for (int j = 0; j < entries.size() && !owner_.stopped_; ++j) {
            const auto& entry = entries.Get(j);
            if ((entry.state() == TRANSFER_COMPLETION_BUFFER_SAFE && !entry.admission_closed())
                || (entry.state() == TRANSFER_COMPLETION_UNKNOWN && entry.admission_closed()))
                owner_.markWorkerSafe(traces[j], workers[i]);
        }
    }
}

std::vector<bool> BlockTreeReclaimer::RtpWorkers::forget(const std::vector<TransferCompletionKey>& traces,
                                                      bool forced, Clock::time_point deadline) {
    const size_t ranks = rankCount();
    std::vector<bool> done(traces.size(), false);
    FunctionRequestPB request;
    request.mutable_completion_forget()->set_transfer_released(forced);
    request.mutable_completion_forget()->set_kvcm_read_released(forced);
    for (const auto& trace : traces)
        encodeCompletionKey(trace, *request.mutable_completion_forget()->add_keys());
    std::vector<size_t> workers(ranks);
    std::iota(workers.begin(), workers.end(), size_t{0});
    auto rpc = callWorkers(*broadcast_, workers, request, deadline, "completion_forget");
    if (!rpc)
        return done;
    std::fill(done.begin(), done.end(), true);
    for (size_t i = 0; i < ranks; ++i) {
        auto reply = rpc->responseIfSucceeded(i, deadline);
        if (!reply || !reply->has_completion_forget())
            return std::vector<bool>(traces.size(), false);
        const auto& response = reply->completion_forget();
        if (response.worker_case() != TransferCompletionForgetResponsePB::kRank || response.rank() != i
            || static_cast<size_t>(response.entries_size()) != traces.size())
            return std::vector<bool>(traces.size(), false);
        for (size_t j = 0; j < traces.size(); ++j) {
            const auto& entry = response.entries(j);
            done[j] = done[j] && decodeCompletionTraceId(entry.key()) == traces[j].trace_id
                      && entry.status() == TRANSFER_FORGET_DONE;
        }
    }
    return done;
}

bool BlockTreeReclaimer::executeFunction(BlockTreeReclaimer* owner, int rank, const FunctionRequestPB& request, FunctionResponsePB& response, Clock::time_point deadline) {
    if (request.has_completion_forget()) {
        auto* forget_response = response.mutable_completion_forget();
        forget_response->Clear();
        forget_response->set_rank(static_cast<uint32_t>(rank));
        const auto& keys = request.completion_forget().keys();
        if (static_cast<size_t>(keys.size()) > kForgetBatchSize) {
            RTP_LLM_LOG_WARNING("completion forget batch exceeds limit: %d", keys.size());
            return false;
        }
        for (const auto& key : keys) {
            auto* entry = forget_response->add_entries();
            entry->mutable_key()->CopyFrom(key);
            const auto trace_id = decodeCompletionTraceId(key);
            auto result = ForgetResult::INVALID;
            if (!trace_id.empty())
                result = owner ? owner->forgetOne(trace_id, request.completion_forget().transfer_released() || request.completion_forget().kvcm_read_released()) : ForgetResult::FAILED;
            switch (result) {
                case ForgetResult::DONE:
                    entry->set_status(TRANSFER_FORGET_DONE);
                    break;
                case ForgetResult::RUNNING:
                    entry->set_status(TRANSFER_FORGET_RUNNING);
                    break;
                case ForgetResult::INVALID:
                    entry->set_status(TRANSFER_FORGET_INVALID);
                    break;
                default:
                    entry->set_status(TRANSFER_FORGET_FAILED);
                    break;
            }
        }
        return true;
    }
    if (request.has_completion_query()) {
        auto* query_response = response.mutable_completion_query();
        query_response->Clear();
        query_response->set_rank(static_cast<uint32_t>(rank));
        const auto& keys = request.completion_query().keys();
        if (static_cast<size_t>(keys.size()) > kQueryBatchSize)
            return false;
        const bool batch = owner && keys.size() > 1;
        if (batch)
            deadline = std::min(deadline, Clock::now() + std::chrono::milliseconds(owner->timeout_ms_));
        for (int i = 0; i < keys.size(); ++i) {
            auto key_deadline = deadline;
            if (batch) {
                const auto now = Clock::now();
                if (now >= deadline)
                    break;
                key_deadline = now + (deadline - now) / (keys.size() - i);
            }
            const auto& key = keys.Get(i);
            const auto trace_id = decodeCompletionTraceId(key);
            const auto state = owner ? owner->queryOne(trace_id, key_deadline) : State::UNKNOWN;
            auto* entry = query_response->add_entries();
            entry->mutable_key()->CopyFrom(key);
            switch (state) {
                case State::REJECTED:
                    entry->set_state(TRANSFER_COMPLETION_UNKNOWN);
                    entry->set_admission_closed(true);
                    break;
                case State::RUNNING:
                    entry->set_state(TRANSFER_COMPLETION_RUNNING);
                    break;
                case State::BUFFER_SAFE:
                    entry->set_state(TRANSFER_COMPLETION_BUFFER_SAFE);
                    break;
                default:
                    entry->set_state(TRANSFER_COMPLETION_UNKNOWN);
                    break;
            }
        }
        return true;
    }
    return false;
}

}
