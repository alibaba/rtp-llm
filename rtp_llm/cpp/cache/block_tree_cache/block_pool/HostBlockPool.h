#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/IBlockPool.h"

namespace rtp_llm {

struct HostBlockPoolConfig: public BlockPoolConfigBase {
    size_t payload_bytes{0};
    size_t stride_bytes{0};
    size_t alignment{4096};
};

struct HostBlockBuffer {
    BlockIdxType block;
    void*        addr;
    size_t       payload_bytes;
    size_t       stride_bytes;
};

// Executor-owned address space. Native block 1 names the first usable row.
class HostBlockRows {
public:
    HostBlockRows(const HostBlockPoolConfig& config, void* base, size_t mapped_bytes,
                  size_t first_offset, std::shared_ptr<void> owner = {});
    static size_t requiredBytes(const HostBlockPoolConfig& config, size_t first_offset);
    HostBlockBuffer blockBuffer(BlockIdxType block) const;

private:
    size_t capacity_, payload_, stride_;
    std::shared_ptr<void> owner_;
    uint8_t* first_;
};

class HostBlockPool: public IBlockPool {
public:
    explicit HostBlockPool(std::shared_ptr<const HostBlockPoolConfig> config);
    ~HostBlockPool() override;

    // Engine schedulers allocate IDs only. In-process C clients may borrow rows.
    bool initBacking(std::shared_ptr<HostBlockRows> rows);
    bool initBacking(void* base, size_t mapped_bytes, size_t first_usable_offset, std::shared_ptr<void> owner = {});
    void initDelegated();
    const std::shared_ptr<HostBlockRows>& localRows() const { return local_rows_; }
    const HostBlockPoolConfig& config() const;

    // Address lookup does not acquire a reference. The caller holds a lease
    // while accessing the bytes and keeps borrowed backing alive until close.
    HostBlockBuffer blockBuffer(BlockIdxType block) const;

    size_t payloadBytes() const;
    size_t strideBytes() const;
    size_t blockSizeBytes() const override;

    std::string debugString() const override;

private:
    std::shared_ptr<HostBlockRows> local_rows_;
};

}  // namespace rtp_llm
