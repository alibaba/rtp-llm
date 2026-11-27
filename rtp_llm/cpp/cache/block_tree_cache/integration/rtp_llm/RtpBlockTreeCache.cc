#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeReclaimer.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeTaskPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferRequestConverter.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

bool BlockTreeCache::executeFunction(BlockTreeCache*          cache,
                                     int                      rank,
                                     const FunctionRequestPB& request,
                                     FunctionResponsePB&      response,
                                     std::chrono::steady_clock::time_point deadline,
                                     bool is_pp) {
    switch (request.request_case()) {
        case FunctionRequestPB::kCompletionQuery:
        case FunctionRequestPB::kCompletionForget:
            return BlockTreeReclaimer::executeFunction(
                cache ? cache->reclaimer_.get() : nullptr, rank, request, response, deadline);
        case FunctionRequestPB::kRemoteRequest:
            if (!cache || !cache->storage_backend_) {
                RTP_LLM_LOG_WARNING("remote storage backend is not initialized");
                return false;
            }
            return cache->storage_backend_->executeRemoteRequest(request.remote_request(), response);
        case FunctionRequestPB::kMemRequest: {
            if (!cache) {
                RTP_LLM_LOG_WARNING("block tree cache is not initialized");
                return false;
            }
            RTP_LLM_LOG_INFO("transfer_lifecycle event=rpc_execute_enter trace=%lu request=%ld rank=%ld timeout_ms=%ld",
                             request.mem_request().transfer_trace_id(),
                             request.mem_request().transfer_request_id(),
                             static_cast<int64_t>(rank),
                             request.mem_request().timeout_ms());
            std::vector<size_t> wire_item_indices;
            auto& reply = *response.mutable_mem_response();
            auto task = BlockTransferRequestConverter::decodeTransferTask(
                request.mem_request(), cache->groupSets(), reply, is_pp ? &wire_item_indices : nullptr);
            if (!task) {
                return true;
            }
            auto status = cache->executeTransfer(std::move(*task));
            const size_t wire_item_count = static_cast<size_t>(request.mem_request().copy_items_size());
            if (is_pp && wire_item_indices.size() != wire_item_count) {
                status.expandBlockErrors(wire_item_indices.size());
                if (status.block_errors.size() != wire_item_indices.size()) {
                    status = {ErrorInfo(ErrorCode::TRANSFER_COMPLETION_UNKNOWN, "invalid local block transfer result"),
                              CacheCopyError::RPC_FAILED};
                    status.expandBlockErrors(wire_item_indices.size());
                }
                std::vector<CacheCopyError> wire_errors(wire_item_count, CacheCopyError::NONE);
                for (size_t index = 0; index < wire_item_indices.size(); ++index) {
                    wire_errors[wire_item_indices[index]] = status.blockError(index);
                }
                status.block_errors = std::move(wire_errors);
            }
            BlockTransferRequestConverter::encodeTransferResult(reply, status);
            RTP_LLM_LOG_INFO("transfer_lifecycle event=rpc_execute_exit trace=%lu rank=%ld code=%ld buffer_safe=%d",
                             request.mem_request().transfer_trace_id(),
                             static_cast<int64_t>(rank),
                             static_cast<int64_t>(status.status.code()),
                             status.buffer_safe);
            return true;
        }
        default:
            RTP_LLM_LOG_WARNING("unsupported cache RPC request type");
            return false;
    }
}

}  // namespace rtp_llm
