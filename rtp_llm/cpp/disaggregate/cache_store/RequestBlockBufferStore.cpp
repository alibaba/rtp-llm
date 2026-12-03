#include "rtp_llm/cpp/disaggregate/cache_store/RequestBlockBufferStore.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/NoBlockCopy.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include <torch/torch.h>

namespace rtp_llm {

RequestBlockBufferStore::RequestBlockBufferStore(const std::shared_ptr<MemoryUtil>& memory_util):
    memory_util_(memory_util) {}

void RequestBlockBufferStore::stop() {
    std::unique_lock<std::shared_mutex> lock(request_cache_map_mutex_);
    auto                                tmp_buffers = std::move(request_cache_map_);
    expired_request_caches_.clear();
    request_expiry_times_.clear();
    lock.unlock();

    // avoid deadlock
    tmp_buffers.clear();
}

bool RequestBlockBufferStore::setRequestBlockBuffer(const std::shared_ptr<RequestBlockBuffer>& request_block_buffer) {
    auto store_request_block_buffer = getOrInsertRequestBlockBuffer(request_block_buffer->getRequestId());
    if (store_request_block_buffer == nullptr) {
        RTP_LLM_LOG_WARNING("set request block buffer failed to get block buffer, request id %s",
                            request_block_buffer->getRequestId().c_str());
        return false;
    }

    auto                                      blocks = request_block_buffer->getBlocks();
    std::vector<std::shared_ptr<BlockBuffer>> valid_blocks;
    std::vector<std::shared_ptr<BlockBuffer>> staging_blocks;
    valid_blocks.reserve(blocks.size());
    for (auto iter : blocks) {
        auto& block = iter.second;
        if (isValidBlock(block)) {
            valid_blocks.push_back(block);
            continue;
        }
        // A later publication of a key that is already staged for this request
        // (the per-layer writer and the end-of-prefill publisher both cover the
        // same blocks) must not pay a second device copy.
        if (auto staged = store_request_block_buffer->getBlock(block->key);
            staged != nullptr && staged->len == block->len && isValidBlock(staged)) {
            continue;
        }
        staging_blocks.push_back(block);
    }

    if (!staging_blocks.empty()) {
        auto staged = makeValidBlocks(staging_blocks);
        if (staged.size() != staging_blocks.size()) {
            RTP_LLM_LOG_WARNING("set request block buffer failed to make valid blocks, request id %s, block count %zu",
                                request_block_buffer->getRequestId().c_str(),
                                staging_blocks.size());
            return false;
        }
        valid_blocks.insert(valid_blocks.end(), staged.begin(), staged.end());
    }

    if (!valid_blocks.empty()) {
        store_request_block_buffer->addBlocks(valid_blocks);
    }
    return true;
}

bool RequestBlockBufferStore::setRequestBlockBufferWatchFunc(const std::string&              requestid,
                                                             RequestBlockBuffer::WatchFunc&& watch_func) {
    auto request_block_buffer = getOrInsertRequestBlockBuffer(requestid);
    if (request_block_buffer == nullptr) {
        RTP_LLM_LOG_WARNING("set request block buffer to request block buffer store failed, request id %s",
                            requestid.c_str());
        return false;
    }
    return request_block_buffer->setWatchFunc(std::move(watch_func));
}

bool RequestBlockBufferStore::watchBlocks(const std::string& requestid, const std::vector<std::string>& keys,
                                         RequestBlockBuffer::WatchFunc func) {
    auto buffer = getOrInsertRequestBlockBuffer(requestid);
    return buffer && buffer->watchBlocks(keys, std::move(func));
}

void RequestBlockBufferStore::debugInfo() {
    std::string                         debug = "";
    std::shared_lock<std::shared_mutex> lock(request_cache_map_mutex_);
    std::ostringstream                  oss;
    for (auto block : request_cache_map_) {
        oss << "request id is " << block.first;
        if (block.second == nullptr) {
            oss << " is null";
            continue;
        }
        oss << " block ids: ";
        for (auto s : block.second->getBlocks()) {
            oss << s.first << " ";
        }
        oss << std::endl;
    }
    RTP_LLM_LOG_INFO("reqeut block buffer debug info: %s", oss.str().c_str());
}

std::string RequestBlockBufferStore::debugInfoOnRequest(const std::string& requestid) const {
    std::ostringstream stream;
    auto               request_block_buffer = getRequestBlockBuffer(requestid);
    if (request_block_buffer == nullptr) {
        stream << "request id: " << requestid << " not found or expired";
        return stream.str();
    }
    return request_block_buffer->debugInfo();
}

std::shared_ptr<BlockBuffer> RequestBlockBufferStore::getBlockBuffer(const std::string& requestid,
                                                                     const std::string& blockid) const {
    auto request_block_buffer = getRequestBlockBuffer(requestid);
    if (request_block_buffer == nullptr) {
        return nullptr;
    }
    return request_block_buffer->getBlock(blockid);
}

std::shared_ptr<RequestBlockBuffer> RequestBlockBufferStore::getRequestBlockBuffer(const std::string& requestid) const {
    std::shared_lock<std::shared_mutex> lock(request_cache_map_mutex_);

    auto iter = request_cache_map_.find(requestid);
    if (iter != request_cache_map_.end()) {
        return iter->second;
    }
    return nullptr;
}

std::shared_ptr<RequestBlockBuffer>
RequestBlockBufferStore::getOrInsertRequestBlockBuffer(const std::string& requestid) {
    std::unique_lock<std::shared_mutex> lock(request_cache_map_mutex_);

    auto iter = request_cache_map_.find(requestid);
    if (iter != request_cache_map_.end()) {
        if (iter->second == nullptr) {
            RTP_LLM_LOG_WARNING("request block buffer store try get expired request block buffer, request id %s",
                                requestid.c_str());
        }
        return iter->second;
    }

    auto ret = request_cache_map_.insert(std::make_pair(requestid, std::make_shared<RequestBlockBuffer>(requestid)));
    if (!ret.second) {
        RTP_LLM_LOG_WARNING("request block buffer store new request block buffer to request map failed, request id %s",
                            requestid.c_str());
        return nullptr;
    }

    return ret.first->second;
}

bool RequestBlockBufferStore::isValidBlock(const std::shared_ptr<BlockBuffer>& block) {
    if (memory_util_->isRdmaMode()) {
        return memory_util_->isMemoryMr(block->addr.get(), block->len, block->gpu_mem, block->adopted);
    }
    return block->gpu_mem == false;
}

std::vector<std::shared_ptr<BlockBuffer>>
RequestBlockBufferStore::makeValidBlocks(const std::vector<std::shared_ptr<BlockBuffer>>& blocks) {
    if (!isRuntimeInitialized()) {
        RTP_LLM_LOG_WARNING("make valid blocks failed, device is null, block count %zu", blocks.size());
        return {};
    }

    // One pinned allocation for the whole submission: page-locking host memory is a
    // device-synchronizing driver call, so a per-block allocation turns a multi-GB
    // publication into hundreds of thousands of them.
    constexpr size_t    alignment = 256;
    std::vector<size_t> offsets;
    offsets.reserve(blocks.size());
    size_t total_len = 0;
    for (const auto& block : blocks) {
        offsets.push_back(total_len);
        total_len += (block->len + alignment - 1) / alignment * alignment;
    }

    // Allocate from the caching pinned allocator directly. The block aliases keep the
    // allocation leased until the last response referencing it releases ownership.
    auto tensor = torch::empty({(int64_t)total_len}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
    if (!tensor.defined()) {
        RTP_LLM_LOG_WARNING(
            "make valid blocks failed, alloc %zu bytes failed, block count %zu", total_len, blocks.size());
        return {};
    }
    auto* base = static_cast<char*>(tensor.data_ptr());

    if (!memory_util_->isMemoryMr(base, total_len, false, false) && !memory_util_->regUserMr(base, total_len, false)) {
        RTP_LLM_LOG_WARNING("make valid blocks failed to reg mr, size %zu, block count %zu", total_len, blocks.size());
        return {};
    }

    std::vector<std::shared_ptr<BlockBuffer>> staged_blocks;
    staged_blocks.reserve(blocks.size());
    MultiCopyParams copy_params;
    copy_params.multi_dst.reserve(blocks.size());
    copy_params.multi_src.reserve(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& block = blocks[i];
        auto*       dst   = base + offsets[i];
        // Every alias keeps the backing pinned tensor alive.
        auto addr = std::shared_ptr<void>(dst, [tensor](void*) {});
        staged_blocks.push_back(std::make_shared<BlockBuffer>(block->key, addr, block->len, false, true));

        const auto options = torch::TensorOptions().dtype(torch::kUInt8);
        copy_params.multi_dst.push_back(torch::from_blob(dst, {(int64_t)block->len}, options.device(torch::kCPU)));
        copy_params.multi_src.push_back(torch::from_blob(
            block->addr.get(), {(int64_t)block->len}, options.device(block->gpu_mem ? torch::kCUDA : torch::kCPU)));
    }

    const auto copy_begin_us = currentTimeUs();
    execNoBlockCopy(copy_params);
    RTP_LLM_INTERVAL_LOG(120,
                         INFO,
                         "stage block cache once, block count %zu, size %zu bytes, cost %ldus",
                         blocks.size(),
                         total_len,
                         currentTimeUs() - copy_begin_us);
    return staged_blocks;
}

void RequestBlockBufferStore::delRequestBlockBuffer(const std::string& requestid) {
    std::shared_ptr<RequestBlockBuffer> request_block_buffer;
    {
        std::unique_lock<std::shared_mutex> lock(request_cache_map_mutex_);
        auto                                iter = request_cache_map_.find(requestid);
        if (iter != request_cache_map_.end()) {
            request_block_buffer          = iter->second;
            request_cache_map_[requestid] = nullptr;
        }
    }
    if (request_block_buffer) {
        request_block_buffer->notifyRequestDone();
    }

    {
        std::unique_lock<std::shared_mutex> lock(request_cache_map_mutex_);
        constexpr int64_t                   retention_us = 1000 * 60 * 60;
        const auto                          now_us       = currentTimeUs();
        auto                                current      = request_cache_map_.find(requestid);
        if (current != request_cache_map_.end() && !current->second) {
            request_expiry_times_[requestid] = now_us;
            expired_request_caches_.push_back({requestid, now_us});
        }

        // Expire oldest entries; a repeated deletion refreshes the tombstone.
        while (!expired_request_caches_.empty() && now_us - expired_request_caches_.front().second > retention_us) {
            const auto& expired = expired_request_caches_.front();
            auto        latest  = request_expiry_times_.find(expired.first);
            if (latest != request_expiry_times_.end() && latest->second == expired.second) {
                auto cached = request_cache_map_.find(expired.first);
                if (cached != request_cache_map_.end() && !cached->second) {
                    request_cache_map_.erase(cached);
                }
                request_expiry_times_.erase(latest);
            }
            expired_request_caches_.pop_front();
        }
    }
}

bool RequestBlockBufferStore::regUserBuffers(const std::vector<std::shared_ptr<BlockBuffer>>& buffers) {
    std::unique_lock<std::shared_mutex> lock(buffer_map_mutex_);
    for (auto& buffer : buffers) {
        buffer_map_[buffer->key] = buffer;
    }
    RTP_LLM_LOG_INFO("reg user buffer count %d", buffers.size());
    return true;
}

std::shared_ptr<BlockBuffer> RequestBlockBufferStore::findUserBuffer(const std::string& key) {
    std::shared_lock<std::shared_mutex> lock(buffer_map_mutex_);
    auto                                it = buffer_map_.find(key);
    if (it == buffer_map_.end()) {
        RTP_LLM_LOG_INFO("find user buffer failed, key %s, current count %d", key.c_str(), buffer_map_.size());
        return nullptr;
    }
    return it->second;
}

}  // namespace rtp_llm
