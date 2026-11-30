#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"

#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace rtp_llm {
namespace {

std::shared_ptr<const HostBlockPoolConfig>
validateHostBlockPoolConfig(std::shared_ptr<const HostBlockPoolConfig> config) {
    if (!config || config->pool_type != BlockPoolType::HOST || config->physical_block_count <= 1
        || config->growable) {
        throw std::invalid_argument("Host block pool requires a fixed positive capacity");
    }
    return config;
}

}  // namespace

HostBlockPool::HostBlockPool(std::shared_ptr<const HostBlockPoolConfig> config):
    IBlockPool(validateHostBlockPoolConfig(std::move(config))) {}

HostBlockPool::~HostBlockPool() = default;

const HostBlockPoolConfig& HostBlockPool::config() const {
    return configAs<HostBlockPoolConfig>(BlockPoolType::HOST);
}

size_t HostBlockRows::requiredBytes(const HostBlockPoolConfig& cfg, size_t first_offset) {
    if (!cfg.payload_bytes || cfg.stride_bytes < cfg.payload_bytes || !cfg.alignment
        || cfg.stride_bytes % cfg.alignment || first_offset % cfg.alignment || cfg.physical_block_count <= 1)
        throw std::invalid_argument("Invalid Host block layout for pool " + cfg.pool_name);
    const size_t usable = cfg.physical_block_count - 1;
    if (usable > (std::numeric_limits<size_t>::max() - first_offset) / cfg.stride_bytes)
        throw std::invalid_argument("Host block backing size overflow for pool " + cfg.pool_name);
    return first_offset + usable * cfg.stride_bytes;
}

HostBlockRows::HostBlockRows(const HostBlockPoolConfig& cfg, void* base, size_t mapped_bytes,
                             size_t first_offset, std::shared_ptr<void> owner):
    capacity_(cfg.physical_block_count - 1), payload_(cfg.payload_bytes), stride_(cfg.stride_bytes),
    owner_(std::move(owner)) {
    const auto needed = requiredBytes(cfg, first_offset);
    const auto address = reinterpret_cast<uintptr_t>(base);
    if (!base || needed > mapped_bytes || address % cfg.alignment
        || mapped_bytes > std::numeric_limits<uintptr_t>::max() - address)
        throw std::invalid_argument("Invalid Host backing for pool " + cfg.pool_name);
    first_ = static_cast<uint8_t*>(base) + first_offset;
}

HostBlockBuffer HostBlockRows::blockBuffer(BlockIdxType block) const {
    if (block <= 0 || static_cast<size_t>(block) > capacity_)
        throw std::invalid_argument("Host block is outside the worker mapping");
    return {block, first_ + static_cast<size_t>(block - 1) * stride_, payload_, stride_};
}

bool HostBlockPool::initBacking(void* base, size_t mapped_bytes, size_t first_offset, std::shared_ptr<void> owner) {
    return initBacking(std::make_shared<HostBlockRows>(config(), base, mapped_bytes, first_offset, std::move(owner)));
}

bool HostBlockPool::initBacking(std::shared_ptr<HostBlockRows> rows) {
    if (!rows || initialized())
        throw std::logic_error("Invalid local Host backing for pool " + poolName());
    local_rows_ = std::move(rows);
    markInitialized();
    return true;
}

void HostBlockPool::initDelegated() {
    if (initialized()) {
        throw std::logic_error("Host block pool is already initialized: " + poolName());
    }
    markInitialized();
}

HostBlockBuffer HostBlockPool::blockBuffer(BlockIdxType block) const {
    if (!local_rows_)
        throw std::invalid_argument("Host backing is unavailable in pool " + poolName());
    return local_rows_->blockBuffer(block);
}

size_t HostBlockPool::payloadBytes() const {
    return config().payload_bytes;
}

size_t HostBlockPool::strideBytes() const {
    return config().stride_bytes;
}

size_t HostBlockPool::blockSizeBytes() const {
    return payloadBytes();
}

std::string HostBlockPool::debugString() const {
    std::ostringstream oss;
    oss << "HostBlockPool{" << IBlockPool::debugString() << ", payload_bytes=" << payloadBytes()
        << ", stride_bytes=" << strideBytes() << "}";
    return oss.str();
}

}  // namespace rtp_llm
