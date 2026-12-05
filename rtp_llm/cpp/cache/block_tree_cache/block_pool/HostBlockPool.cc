#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"

#include <limits>
#include <utility>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <sstream>

#include <sys/mman.h>
#include <unistd.h>

#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

namespace {

std::shared_ptr<const HostBlockPoolConfig>
validateHostBlockPoolConfig(const std::shared_ptr<const HostBlockPoolConfig>& config) {
    RTP_LLM_CHECK(config != nullptr);
    RTP_LLM_CHECK_WITH_INFO(config->physical_block_count > 1,
                            "host block pool [%s] physical_block_count must be > 1",
                            config->pool_name.c_str());
    return config;
}

// Exclude the host block pool backing from core dumps (mirrors the removed legacy pool
// behavior). Best-effort: failures and the absence of MADV_DONTDUMP only warn and never
// fail initialization.
void markHostBlockPoolDontDump(const char* pool_name, void* ptr, size_t size) {
#ifdef MADV_DONTDUMP
    if (ptr == nullptr || size == 0) {
        return;
    }

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        page_size = 4096;
    }

    const auto begin         = reinterpret_cast<uintptr_t>(ptr);
    const auto page_mask     = static_cast<uintptr_t>(page_size - 1);
    const auto aligned_begin = begin & ~page_mask;
    const auto aligned_end   = (begin + size + page_mask) & ~page_mask;
    const auto aligned_size  = static_cast<size_t>(aligned_end - aligned_begin);

    if (madvise(reinterpret_cast<void*>(aligned_begin), aligned_size, MADV_DONTDUMP) != 0) {
        RTP_LLM_LOG_WARNING("madvise MADV_DONTDUMP failed for host block pool, pool_name=%s ptr=%p, size=%zu, "
                            "error=%s",
                            pool_name,
                            ptr,
                            size,
                            std::strerror(errno));
    } else {
        RTP_LLM_LOG_INFO("madvise MADV_DONTDUMP success for host block pool, pool_name=%s ptr=%p, size=%zu, "
                         "aligned_ptr=%p, aligned_size=%zu",
                         pool_name,
                         ptr,
                         size,
                         reinterpret_cast<void*>(aligned_begin),
                         aligned_size);
    }
#else
    RTP_LLM_LOG_WARNING(
        "MADV_DONTDUMP is not defined, host block pool may be included in coredump, pool_name=%s ptr=%p, size=%zu",
        pool_name,
        ptr,
        size);
#endif
}

}  // namespace

HostBlockPool::HostBlockPool(std::shared_ptr<const HostBlockPoolConfig> config):
    IBlockPool(validateHostBlockPoolConfig(config)), execution_refs_(config->physical_block_count) {
    RTP_LLM_CHECK(config != nullptr);
    RTP_LLM_CHECK(config->pool_type == BlockPoolType::HOST);
}

HostBlockPool::~HostBlockPool() = default;

HostBlockPool::ExecutionLease::ExecutionLease(std::shared_ptr<HostBlockPool> pool,
                                               BlockIdxType block,
                                               uint64_t generation):
    pool_(std::move(pool)), block_(block), generation_(generation) {}

HostBlockPool::ExecutionLease& HostBlockPool::ExecutionLease::operator=(ExecutionLease&& other) noexcept {
    if (this != &other) {
        reset();
        pool_ = std::move(other.pool_);
        block_ = other.block_;
        generation_ = other.generation_;
    }
    return *this;
}

HostBlockPool::ExecutionLease::~ExecutionLease() {
    reset();
}

HostBlockBuffer HostBlockPool::ExecutionLease::buffer() const {
    return pool_->blockBuffer(block_);
}

HostBlockBuffer HostBlockPool::ExecutionLease::mappedBuffer() const {
    return pool_->mappedBlockBuffer(block_);
}

HostBlockPool::ExecutionLease HostBlockPool::ExecutionLease::retain() const {
    auto retained = pool_->acquireLease(block_, generation_);
    RTP_LLM_CHECK(retained.has_value());
    return std::move(*retained);
}

void HostBlockPool::ExecutionLease::reset() {
    if (pool_) {
        auto pool = std::move(pool_);
        pool->releaseLease(block_);
    }
}

std::optional<HostBlockPool::ExecutionLease> HostBlockPool::allocateLease() {
    auto leases = allocateLeases(1);
    if (!leases) {
        return std::nullopt;
    }
    return std::move(leases->front());
}

std::optional<std::vector<HostBlockPool::ExecutionLease>> HostBlockPool::allocateLeases(size_t count) {
    auto owner = shared_from_this();
    std::vector<ExecutionLease> leases;
    if (count > totalBlocksNum()) {
        return std::nullopt;
    }
    leases.reserve(count);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto blocks = mallocNoLock(count);
    if (!blocks) {
        return std::nullopt;
    }
    for (const auto block : *blocks) {
        execution_refs_[block].count = 1;
        updateActiveBlocksNumNoLock(block, false);
        leases.push_back(ExecutionLease(owner, block, execution_refs_[block].generation));
    }
    return leases;
}

std::optional<HostBlockPool::ExecutionLease> HostBlockPool::acquireLease(
    BlockIdxType block, std::optional<uint64_t> expected_generation) {
    auto owner = shared_from_this();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isAllocatedNoLock(block)) {
        return std::nullopt;
    }
    auto& refs = execution_refs_[block];
    if (expected_generation && *expected_generation != refs.generation) {
        return std::nullopt;
    }
    RTP_LLM_CHECK(refs.count < std::numeric_limits<uint32_t>::max());
    const bool was_active = isActiveNoLock(block);
    const bool was_available = isAvailableNoLock(block);
    ++refs.count;
    updateActiveBlocksNumNoLock(block, was_active);
    updateAvailableBlocksNumNoLock(block, was_available);
    return ExecutionLease(std::move(owner), block, refs.generation);
}

void HostBlockPool::onAllocateNoLock(BlockIdxType block) {
    auto& refs = execution_refs_[block];
    RTP_LLM_CHECK(refs.count == 0 && refs.generation < std::numeric_limits<uint64_t>::max());
    ++refs.generation;
}

bool HostBlockPool::onLastTreeRefNoLock(BlockIdxType block) {
    return !hasExternalRefNoLock(block);
}

bool HostBlockPool::hasExternalRefNoLock(BlockIdxType block) const {
    return execution_refs_[block].count != 0;
}

void HostBlockPool::releaseLease(BlockIdxType block) {
    mutateAllocatedBlocks(
        std::array<BlockIdxType, 1>{block},
        [this](BlockIdxType id) { RTP_LLM_CHECK(hasExternalRefNoLock(id)); },
        [this](BlockIdxType id) {
            const bool was_available = isAvailableNoLock(id);
            if (--execution_refs_[id].count == 0 && treeRefCountNoLock(id) == 0) {
                freeAllocatedBlockNoLock(id);
            }
            updateActiveBlocksNumNoLock(id, true);
            updateAvailableBlocksNumNoLock(id, was_available);
        });
}

const HostBlockPoolConfig& HostBlockPool::config() const {
    return configAs<HostBlockPoolConfig>(BlockPoolType::HOST);
}

bool HostBlockPool::init() {
    const auto& cfg = config();
    RTP_LLM_CHECK_WITH_INFO(
        cfg.payload_bytes > 0, "host block pool [%s] payload_bytes must be > 0", cfg.pool_name.c_str());
    RTP_LLM_CHECK_WITH_INFO(cfg.stride_bytes >= cfg.payload_bytes,
                            "host block pool [%s] stride_bytes [%zu] must be >= payload_bytes [%zu]",
                            cfg.pool_name.c_str(),
                            cfg.stride_bytes,
                            cfg.payload_bytes);
    RTP_LLM_CHECK_WITH_INFO(cfg.alignment > 0, "host block pool [%s] alignment must be > 0", cfg.pool_name.c_str());
    RTP_LLM_CHECK_WITH_INFO(cfg.stride_bytes % cfg.alignment == 0,
                            "host block pool [%s] stride_bytes [%zu] must be a multiple of alignment [%zu]",
                            cfg.pool_name.c_str(),
                            cfg.stride_bytes,
                            cfg.alignment);

    // block 0's slot is allocated as backing but is never handed out by malloc().
    const size_t total_bytes = cfg.physical_block_count * cfg.stride_bytes;
    backing_.emplace(total_bytes, cfg.alignment, cfg.pool_name, cfg.page_locked);
    markHostBlockPoolDontDump(cfg.pool_name.c_str(), backing_->data(), total_bytes);
    static constexpr double kBytesPerMB = 1024.0 * 1024.0;
    RTP_LLM_LOG_INFO("backing selected: pool_name=%s payload_bytes=%zu stride_bytes=%zu "
                     "physical_block_count=%zu total_size=%zu bytes total_size_mb=%.2f ptr=%p",
                     cfg.pool_name.c_str(),
                     cfg.payload_bytes,
                     cfg.stride_bytes,
                     cfg.physical_block_count,
                     total_bytes,
                     static_cast<double>(total_bytes) / kBytesPerMB,
                     backing_->data());

    markInitialized();
    return true;
}

HostBlockBuffer HostBlockPool::blockBuffer(BlockIdxType block) const {
    RTP_LLM_CHECK(initialized());
    RTP_LLM_CHECK(validBlock(block));
    const auto& cfg  = config();
    void*       addr = backing_->data() + static_cast<size_t>(block) * cfg.stride_bytes;
    return HostBlockBuffer{block, addr, cfg.payload_bytes, cfg.stride_bytes};
}

HostBlockBuffer HostBlockPool::mappedBlockBuffer(BlockIdxType block) const {
    auto buffer = blockBuffer(block);
    std::call_once(mapped_once_, [&] { mapped_base_ = backing_->deviceAddress(); });
    buffer.addr = mapped_base_ + static_cast<size_t>(block) * buffer.stride_bytes;
    return buffer;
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
