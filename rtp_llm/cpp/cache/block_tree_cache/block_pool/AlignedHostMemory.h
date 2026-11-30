#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <torch/torch.h>

namespace rtp_llm {

class AlignedHostMemory {
public:
    static constexpr size_t kDefaultMaxRegisterChunkBytes = 256ULL << 30;

    AlignedHostMemory(size_t             usable_bytes,
                      size_t             alignment,
                      const std::string& allocation_name,
                      size_t             block_stride_bytes       = 0,
                      size_t             max_register_chunk_bytes = kDefaultMaxRegisterChunkBytes);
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
