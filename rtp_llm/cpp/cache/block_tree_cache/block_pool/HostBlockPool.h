#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/AlignedHostMemory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/IBlockPool.h"

namespace rtp_llm {

struct HostBlockPoolConfig: public BlockPoolConfigBase {
    size_t payload_bytes{0};
    size_t stride_bytes{0};
    size_t alignment{4096};
    bool   page_locked{true};
};

struct HostBlockBuffer {
    BlockIdxType block;
    void*        addr;
    size_t       payload_bytes;
    size_t       stride_bytes;
};

// The backing stays alive while any request or in-flight execution holds a lease.
class HostBlockPool: public IBlockPool, public std::enable_shared_from_this<HostBlockPool> {
public:
    class ExecutionLease {
    public:
        ExecutionLease(ExecutionLease&& other) noexcept = default;
        ExecutionLease& operator=(ExecutionLease&& other) noexcept;
        ~ExecutionLease();

        BlockIdxType    block() const { return block_; }
        uint64_t        generation() const { return generation_; }
        HostBlockBuffer buffer() const;
        HostBlockBuffer mappedBuffer() const;
        ExecutionLease retain() const;

    private:
        friend class HostBlockPool;
        ExecutionLease(std::shared_ptr<HostBlockPool> pool, BlockIdxType block, uint64_t generation);
        void reset();

        std::shared_ptr<HostBlockPool> pool_;
        BlockIdxType block_;
        uint64_t     generation_;
    };

    // Allocation is published with its first execution reference already installed.
    std::optional<ExecutionLease> allocateLease();
    std::optional<std::vector<ExecutionLease>> allocateLeases(size_t count);
    // A caller selecting a current tree entry holds the tree lock. A caller
    // retaining an earlier descriptor supplies its generation to reject ABA.
    std::optional<ExecutionLease> acquireLease(BlockIdxType block,
                                               std::optional<uint64_t> expected_generation = std::nullopt);

    explicit HostBlockPool(std::shared_ptr<const HostBlockPoolConfig> config);
    ~HostBlockPool() override;

    // Validates payload/stride/alignment, allocates pinned CPU memory, and marks the
    // pool initialized. Allocation failures and invariant violations raise errors.
    bool init();

    // Returns the backing buffer for a valid physical block. RTP_LLM_CHECK-fails if
    // the pool is not initialized or the block index is out of range.
    HostBlockBuffer blockBuffer(BlockIdxType block) const;

    size_t payloadBytes() const;
    size_t strideBytes() const;
    size_t blockSizeBytes() const override;

    std::string debugString() const override;

    // A TP peer uses its local backing address for a page retained by the
    // allocator rank's forward lease until the TP forward fence.
    HostBlockBuffer mappedBlockBuffer(BlockIdxType block) const;

private:
    const HostBlockPoolConfig& config() const;
    void onAllocateNoLock(BlockIdxType block) override;
    bool onLastTreeRefNoLock(BlockIdxType block) override;
    bool hasExternalRefNoLock(BlockIdxType block) const override;
    void releaseLease(BlockIdxType block);

    struct ExecutionRefs {
        uint64_t generation = 0;
        uint32_t count = 0;
    };
    std::optional<AlignedHostMemory> backing_;
    std::vector<ExecutionRefs> execution_refs_;
    mutable std::once_flag mapped_once_;
    mutable uint8_t* mapped_base_ = nullptr;
};

}  // namespace rtp_llm
