#pragma once

#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackendExecutor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackend.h"
#include "rtp_llm/cpp/model_rpc/BroadcastManager.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.grpc.pb.h"

namespace rtp_llm {
class RtpStorageBroadcast {
public:
    explicit RtpStorageBroadcast(std::shared_ptr<BroadcastManager> manager): manager_(std::move(manager)) {}
    size_t workerNum() const { return manager_->workerNum(); }
    const std::vector<std::string>& addresses() const {
        return manager_->workerAddresses();
    }

    std::shared_ptr<BroadcastResult<FunctionRequestPB, FunctionResponsePB>>
    send(std::vector<FunctionRequestPB>& requests, const StorageRequest& operation, int timeout_ms) {
        for (auto& request : requests)
            request.mutable_remote_request()->set_timeout_ms(timeout_ms);
        const auto op   = requests.front().remote_request().op();
        auto       call = [&](const std::shared_ptr<RpcService::Stub>&    stub,
                        const std::shared_ptr<grpc::ClientContext>& context,
                        const FunctionRequestPB&                    request,
                        grpc::CompletionQueue*                      queue) {
            const auto remaining = operation.transfer_task->remainingTimeout();
            if (!remaining)
                throw StorageDeadlineExceeded("KVCM task expired before rank submission");
            context->set_deadline(std::chrono::system_clock::now() + *remaining);
            return stub->AsyncExecuteFunction(context.get(), request, queue);
        };
        return manager_->broadcast<FunctionRequestPB, FunctionResponsePB>(requests,
                                                                          timeout_ms,
                                                                          call,
                                                                          operation.request_id,
                                                                          op == REMOTE_OPERATION_READ ? "REMOTE2D" :
                                                                                                        "D2REMOTE",
                                                                          /*fatal_on_error=*/false);
    }

private:
    std::shared_ptr<BroadcastManager> manager_;
};

// The RTP RPC preserves the grouping of local blocks that share one packed
// URI. A worker resolves its own device addresses from the tags and slots.
class RtpStorageChannel final: public StorageTransferChannel {
public:
    using Send = std::function<bool(std::vector<FunctionRequestPB>, StorageBackendExecutor::OnReceipt)>;
    RtpStorageChannel(RemoteOpType operation, std::string trace, bool packed, Send send):
        operation_(operation), trace_(std::move(trace)), packed_(packed), send_(std::move(send)) {}

    bool dispatch(const StorageTransfer& transfer, StorageBackendExecutor::OnReceipt receive) override {
        std::vector<FunctionRequestPB> requests(transfer.ranks.size());
        for (const auto& rank : transfer.ranks) {
            auto* request = requests.at(rank.participant).mutable_remote_request();
            request->set_op(operation_);
            request->set_trace_id(trace_);
            request->set_storage_instance(transfer.id.instance);
            request->set_storage_operation(transfer.id.operation);
            for (const auto& segment : rank.segments) {
                request->add_uris(segment.location);
                if (packed_)
                    request->add_uri_block_counts(segment.pages.size());
                for (const auto& ref : segment.pages) {
                    request->add_group_tags(ref.tag);
                    request->add_block_ids(ref.page.slot);
                    request->add_block_generations(ref.page.generation);
                }
            }
        }
        return send_(std::move(requests), std::move(receive));
    }
    // This channel is scoped to one broadcast. Its result owns callback
    // delivery; the engine runtime drains the underlying broadcast manager.
    void shutdown() noexcept override {}

private:
    RemoteOpType operation_;
    std::string  trace_;
    bool         packed_;
    Send         send_;
};
}  // namespace rtp_llm
