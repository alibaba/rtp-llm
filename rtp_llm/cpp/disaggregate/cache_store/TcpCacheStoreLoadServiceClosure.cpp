#include "rtp_llm/cpp/disaggregate/cache_store/TcpCacheStoreLoadServiceClosure.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/disaggregate/cache_store/CacheStoreDevicePin.h"
#include "rtp_llm/cpp/disaggregate/cache_store/MemoryUtil.h"
#include <torch/torch.h>
#include <ATen/Parallel.h>
#include "rtp_llm/models_py/bindings/NoBlockCopy.h"
#include "rtp_llm/cpp/disaggregate/cache_store/CacheStoreUtil.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

TcpCacheStoreLoadServiceClosure::~TcpCacheStoreLoadServiceClosure() {
    if (controller_) {
        delete controller_;
    }
    if (request_) {
        delete request_;
    }
    if (response_) {
        delete response_;
    }
}

void TcpCacheStoreLoadServiceClosure::Run() {
    collector_->markRequestCallEnd(currentTimeUs() - response_->response_send_start_time_us());
    if (!tryPinThreadDevice(device_id_, "cache load request")) {
        end(false, CacheStoreErrorCode::LoadErrorUnknown);
        return;
    }

    if (controller_->Failed()) {
        RTP_LLM_LOG_WARNING("cache load request failed, controller err is %d", controller_->GetErrorCode());
        end(false, CacheStoreUtil::fromArpcErrorCode(controller_->GetErrorCode()));
        return;
    }

    if (response_->error_code() != KvCacheStoreServiceErrorCode::EC_SUCCESS) {
        RTP_LLM_LOG_WARNING("cache load request failed, response err is %d", response_->error_code());
        end(false, CacheStoreUtil::fromKvCacheStoreErrorCode(response_->error_code()));
        return;
    }

    // TCP Mode 下需要Copy数据
    if (response_->blocks_size() != request_block_buffer_->getBlocksCount()) {
        RTP_LLM_LOG_WARNING("cache load response block count not equal to request block buffer");
        end(false, CacheStoreErrorCode::LoadBufferTimeout);
        return;
    }

    if (response_->blocks_size() == 0) {
        end(true, CacheStoreErrorCode::None);
        return;
    }
    // The response owns its payload. Decode closes the destination lifetime on
    // every exit, including timeout, before its KV blocks can be recycled.
    auto copy = [this] {
        auto ec = CacheStoreErrorCode::LoadErrorUnknown;
        try {
            ec = copyResponseBlocks();
        } catch (const std::exception& error) {
            RTP_LLM_LOG_WARNING("TCP load copy failed: %s", error.what());
        }
        end(ec == CacheStoreErrorCode::None, ec);
    };
    if (request_block_buffer_->copy_lifetime) {
        at::launch(std::move(copy));
    } else {
        copy();
    }
}

CacheStoreErrorCode TcpCacheStoreLoadServiceClosure::copyResponseBlocks() {
    std::shared_lock<std::shared_mutex> lease;
    if (const auto& lifetime = request_block_buffer_->copy_lifetime) {
        lease = std::shared_lock(lifetime->mutex);
        if (!lifetime->open) {
            return CacheStoreErrorCode::LoadBufferTimeout;
        }
    }
    if (!tryPinThreadDevice(device_id_, "TCP load copy worker")) {
        return CacheStoreErrorCode::LoadErrorUnknown;
    }
    MultiCopyParams copies;
    copies.multi_dst.reserve(response_->blocks_size());
    copies.multi_src.reserve(response_->blocks_size());
    for (int i = 0; i < response_->blocks_size(); i++) {
        const auto& block        = response_->blocks(i);
        auto        unload_block = request_block_buffer_->getBlock(block.key());

        if (unload_block == nullptr || block.len() != unload_block->len || block.content().size() != block.len()) {
            RTP_LLM_LOG_WARNING("can not find match block %s from response, request is %s",
                                block.key().c_str(),
                                request_block_buffer_->getRequestId().c_str());
            return CacheStoreErrorCode::LoadBufferTimeout;
        }

        auto dst_tensor = torch::from_blob(
            unload_block->addr.get(),
            {(int64_t)unload_block->len},
            torch::TensorOptions().dtype(torch::kUInt8).device(unload_block->gpu_mem ? torch::kCUDA : torch::kCPU));
        auto src_tensor = torch::from_blob(const_cast<char*>(block.content().data()),
                                           {(int64_t)block.len()},
                                           torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
        copies.multi_dst.emplace_back(std::move(dst_tensor));
        copies.multi_src.emplace_back(std::move(src_tensor));
    }
    execNoBlockCopy(copies);
    return CacheStoreErrorCode::None;
}

void TcpCacheStoreLoadServiceClosure::end(bool success, CacheStoreErrorCode ec) {
    collector_->markEnd(success);
    callback_(success, ec);
    delete this;
}

}  // namespace rtp_llm
