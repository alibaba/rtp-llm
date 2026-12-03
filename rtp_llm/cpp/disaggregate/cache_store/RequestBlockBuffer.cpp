#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include "rtp_llm/cpp/disaggregate/cache_store/RequestBlockBuffer.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

RequestBlockBuffer::RequestBlockBuffer(const std::string& requestid, const std::string& request_key):
    requestid_(requestid), request_key_(request_key) {}

RequestBlockBuffer::RequestBlockBuffer(const std::string& requestid, std::shared_ptr<torch::Event> event):
    requestid_(requestid), event_(std::move(event)) {}

RequestBlockBuffer::~RequestBlockBuffer() {}

void RequestBlockBuffer::notifyRequestDone() {
    std::unordered_set<WatchPtr> pending;
    {
        std::unique_lock lock(blocks_mutex_);
        request_done_ = true;
        for (auto& entry : pending_by_key_) {
            pending.insert(entry.second.begin(), entry.second.end());
        }
        pending_by_key_.clear();
    }
    for (const auto& watch : pending) {
        (*watch)(false, {});
    }
    // request block buffer 关联的request已经结束，触发所有回调
    triggerWatchFunc(false, {});
}

const std::string& RequestBlockBuffer::getRequestId() const {
    return requestid_;
}

const std::string& RequestBlockBuffer::getRequestKey() const {
    return request_key_.empty() ? requestid_ : request_key_;
}

const torch::Event* RequestBlockBuffer::getEvent() const {
    return event_.get();
}

std::unordered_map<std::string, std::shared_ptr<BlockBuffer>> RequestBlockBuffer::getBlocks() const {
    std::shared_lock<std::shared_mutex> lock(blocks_mutex_);
    return blocks_;
}

std::shared_ptr<BlockBuffer> RequestBlockBuffer::getBlock(const std::string& id) const {
    std::shared_lock<std::shared_mutex> lock(blocks_mutex_);

    auto iter = blocks_.find(id);
    if (iter != blocks_.end()) {
        return iter->second;
    }
    return nullptr;
}

size_t RequestBlockBuffer::getBlocksCount() const {
    std::shared_lock<std::shared_mutex> lock(blocks_mutex_);
    return blocks_.size();
}

size_t RequestBlockBuffer::getBlocksSize() const {
    std::shared_lock<std::shared_mutex> lock(blocks_mutex_);
    return blocks_size_;
}

void RequestBlockBuffer::addBlock(const std::shared_ptr<BlockBuffer>& block) {
    if (block == nullptr) {
        return;
    }

    addBlocks({block});
}

void RequestBlockBuffer::addBlock(
    const std::string& key, const std::shared_ptr<void>& addr, uint32_t len, bool gpu_mem, bool adopted) {
    auto block = std::make_shared<BlockBuffer>(key, addr, len, gpu_mem, adopted);
    addBlock(block);
}

void RequestBlockBuffer::addBlocks(const std::vector<std::shared_ptr<BlockBuffer>>& blocks) {
    std::unordered_map<WatchPtr, std::vector<std::shared_ptr<BlockBuffer>>> ready;
    {
        std::unique_lock<std::shared_mutex> lock(blocks_mutex_);
        for (auto& block : blocks) {
            blocks_[block->key] = block;
            blocks_size_ += block->len;
            auto it = pending_by_key_.find(block->key);
            if (it != pending_by_key_.end()) {
                for (const auto& watch : it->second) {
                    ready[watch].push_back(block);
                }
                pending_by_key_.erase(it);
            }
        }
    }

    triggerWatchFunc(true, blocks);
    for (const auto& entry : ready) {
        (*entry.first)(true, entry.second);
    }
}

bool RequestBlockBuffer::watchBlocks(const std::vector<std::string>& keys, WatchFunc watch) {
    auto callback = std::make_shared<WatchFunc>(std::move(watch));
    std::vector<std::shared_ptr<BlockBuffer>> ready;
    {
        std::unique_lock lock(blocks_mutex_);
        if (request_done_) {
            return false;
        }
        for (const auto& key : keys) {
            auto it = blocks_.find(key);
            if (it == blocks_.end()) {
                pending_by_key_[key].push_back(callback);
            } else {
                ready.push_back(it->second);
            }
        }
    }
    if (!ready.empty() || keys.empty()) {
        (*callback)(true, ready);
    }
    return true;
}

bool RequestBlockBuffer::isValid() const {
    std::shared_lock<std::shared_mutex> lock(blocks_mutex_);
    for (auto iter : blocks_) {
        if (iter.second->addr == nullptr || iter.second->len == 0) {
            return false;
        }
    }
    return true;
}

bool RequestBlockBuffer::setWatchFunc(RequestBlockBuffer::WatchFunc&& watch_func) {
    // set callback
    {
        std::unique_lock<std::shared_mutex> lock(watch_func_mutex_);
        watch_funcs_.push_back(watch_func);
    }

    // current blocks trigger once
    // set callback then trigger will not miss new blocks
    std::vector<std::shared_ptr<BlockBuffer>> blocks;
    {
        std::shared_lock<std::shared_mutex> lock(blocks_mutex_);
        for (auto iter : blocks_) {
            blocks.push_back(iter.second);
        }
    }
    if (!blocks.empty()) {
        triggerWatchFunc(true, blocks);
    }
    return true;
}

void RequestBlockBuffer::triggerWatchFunc(bool ok, const std::vector<std::shared_ptr<BlockBuffer>>& blocks) {
    std::vector<WatchFunc> tmp_watch_funcs;
    {
        std::shared_lock<std::shared_mutex> lock(watch_func_mutex_);
        tmp_watch_funcs = watch_funcs_;
    }

    for (auto watch_func : tmp_watch_funcs) {
        if (watch_func) {
            watch_func(ok, blocks);
        }
    }
}

std::string RequestBlockBuffer::debugInfo() const {
    std::ostringstream stream;
    stream << "request id: " << requestid_;
    if (!request_key_.empty()) {
        stream << ", request key: " << request_key_;
    }
    stream << ", blocks count: " << getBlocksCount();
    if (!watch_funcs_.empty()) {
        stream << ", has watch func";
    } else {
        stream << ", no watch func";
    }
    stream << ", block keys: ";
    auto blocks = getBlocks();
    for (const auto& block : blocks) {
        stream << block.first << " ";
    }
    return stream.str();
}

}  // namespace rtp_llm
