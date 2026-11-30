#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <torch/torch.h>

#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"

namespace rtp_llm {

std::shared_ptr<HostBlockRows> allocatePinnedHostRows(const HostBlockPoolConfig& config);

class AlignedHostMemory {
public:
    AlignedHostMemory(size_t usable_bytes, size_t alignment, const std::string& allocation_name);
    ~AlignedHostMemory();

    uint8_t* data() const;
    bool     isRegistered() const;
    size_t   backingBytes() const;

private:
    std::shared_ptr<void> pinned_allocation_;
    torch::Tensor         backing_;
    uint8_t*              data_{nullptr};
    int                   shared_memory_fd_{-1};
    size_t                backing_bytes_{0};
    bool                  registered_{false};
};

}  // namespace rtp_llm
