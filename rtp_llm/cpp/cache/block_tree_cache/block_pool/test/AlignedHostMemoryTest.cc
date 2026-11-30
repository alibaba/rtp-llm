#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/AlignedHostMemory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostMemoryRegistration.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include <ATen/cuda/CachingHostAllocator.h>
// torch/cuda.h exposes torch::cuda::is_available()/synchronize() on both the CUDA and ROCm
// (USING_ROCM) backends; the same standard API is used either way.
#include <torch/cuda.h>
#include <gtest/gtest.h>

#if USING_CUDA
#include <ATen/cuda/CachingHostAllocator.h>
#endif

namespace rtp_llm {
namespace {

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value): name_(name) {
        if (const char* old = std::getenv(name)) {
            old_value_ = old;
        }
        if ((value == nullptr ? unsetenv(name) : setenv(name, value, 1)) != 0) {
            throw std::runtime_error("environment update failed");
        }
    }

    ~ScopedEnvVar() {
        if (old_value_) {
            (void)setenv(name_.c_str(), old_value_->c_str(), 1);
        } else {
            (void)unsetenv(name_.c_str());
        }
    }

private:
    std::string                name_;
    std::optional<std::string> old_value_;
};

TEST(AlignedHostMemoryTest, AllocatesAlignedWritablePinnedMemory) {
    constexpr size_t kUsableBytes = 8192;
    constexpr size_t kAlignment   = 4096;

    AlignedHostMemory memory(kUsableBytes, kAlignment, "test aligned host memory");

    ASSERT_NE(memory.data(), nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(memory.data()) % kAlignment, 0);
    const auto tensor = torch::from_blob(memory.data(), {kUsableBytes}, torch::TensorOptions().dtype(torch::kUInt8));
    EXPECT_TRUE(tensor.is_pinned());
#if USING_ROCM
    EXPECT_EQ(torch::count_nonzero(tensor).item<int64_t>(), 0);
#endif

    memory.data()[0]                = 0x12;
    memory.data()[kUsableBytes - 1] = 0x34;
    EXPECT_EQ(memory.data()[0], 0x12);
    EXPECT_EQ(memory.data()[kUsableBytes - 1], 0x34);
}

TEST(AlignedHostMemoryTest, RejectsOverflowAndZeroAlignmentBeforeAllocation) {
    EXPECT_THROW(AlignedHostMemory(std::numeric_limits<size_t>::max(), 4096, "overflow"), std::overflow_error);
    EXPECT_THROW(AlignedHostMemory(static_cast<size_t>(std::numeric_limits<int64_t>::max()), 1, "signed overflow"),
                 std::overflow_error);
    EXPECT_THROW(AlignedHostMemory(64, 0, "zero alignment"), std::invalid_argument);
}

#if USING_CUDA
TEST(AlignedHostMemoryTest, DefaultCudaAllocationKeepsExactLargeSizeOutsideTorchCache) {
    constexpr size_t kGiB         = 1024ULL * 1024 * 1024;
    constexpr size_t kUsableBytes = 33 * kGiB;
    constexpr size_t kAlignment   = 4096;
    ScopedEnvVar     pin_mode("RTP_LLM_HOST_BLOCK_POOL_PIN_MODE", nullptr);

    auto* allocator = at::getHostAllocator(at::kCUDA);
    allocator->empty_cache();
    const auto before = allocator->get_stats();

    {
        AlignedHostMemory memory(kUsableBytes, kAlignment, "default CUDA allocation size test");
        ASSERT_NE(memory.data(), nullptr);
        EXPECT_FALSE(memory.isRegistered());
        EXPECT_EQ(memory.backingBytes(), kUsableBytes + kAlignment);
        const auto tensor =
            torch::from_blob(memory.data(), {kUsableBytes}, torch::TensorOptions().dtype(torch::kUInt8));
        EXPECT_TRUE(tensor.is_pinned());

        const auto during = allocator->get_stats();
        EXPECT_EQ(during.allocated_bytes.current, before.allocated_bytes.current);
        EXPECT_EQ(during.active_bytes.current, before.active_bytes.current);
    }
}

TEST(AlignedHostMemoryTest, TorchPinnedAllocatorRoundsLargeAllocationToPowerOfTwo) {
    constexpr size_t kGiB          = 1024ULL * 1024 * 1024;
    constexpr size_t kUsableBytes  = 33 * kGiB;
    constexpr size_t kAlignment    = 4096;
    constexpr size_t kRoundedBytes = 64 * kGiB;
    ScopedEnvVar     pin_mode("RTP_LLM_HOST_BLOCK_POOL_PIN_MODE", "allocator");

    auto* allocator = at::getHostAllocator(at::kCUDA);
    allocator->empty_cache();
    const auto before = allocator->get_stats();

    {
        AlignedHostMemory memory(kUsableBytes, kAlignment, "pinned allocator rounding test");
        ASSERT_NE(memory.data(), nullptr);

        const auto during = allocator->get_stats();
        EXPECT_EQ(during.allocated_bytes.current - before.allocated_bytes.current, kRoundedBytes);
        EXPECT_EQ(during.active_bytes.current - before.active_bytes.current, kRoundedBytes);
    }

    allocator->empty_cache();
}

TEST(AlignedHostMemoryTest, RegisteredPinnedAllocationKeepsExactLargeSize) {
    if (!hostMemoryRegistrationSupported()) {
        GTEST_SKIP() << "host memory registration is not supported by this device backend";
    }
    constexpr size_t kGiB         = 1024ULL * 1024 * 1024;
    constexpr size_t kUsableBytes = 33 * kGiB;
    constexpr size_t kAlignment   = 4096;
    ScopedEnvVar     pin_mode("RTP_LLM_HOST_BLOCK_POOL_PIN_MODE", "register");

    auto* allocator = at::getHostAllocator(at::kCUDA);
    allocator->empty_cache();
    const auto before = allocator->get_stats();

    {
        AlignedHostMemory memory(kUsableBytes, kAlignment, "registered pinned allocation size test");
        ASSERT_NE(memory.data(), nullptr);
        EXPECT_TRUE(memory.isRegistered());
        EXPECT_EQ(memory.backingBytes(), kUsableBytes + kAlignment);
        const auto tensor =
            torch::from_blob(memory.data(), {kUsableBytes}, torch::TensorOptions().dtype(torch::kUInt8));
        EXPECT_TRUE(tensor.is_pinned());

        const auto during = allocator->get_stats();
        EXPECT_EQ(during.allocated_bytes.current, before.allocated_bytes.current);
        EXPECT_EQ(during.active_bytes.current, before.active_bytes.current);
    }
}
#endif

TEST(AlignedHostMemoryTest, MemfdRegisteredPinnedAllocationIsWritable) {
    if (!hostMemoryRegistrationSupported()) {
        GTEST_SKIP() << "host memory registration is not supported by this device backend";
    }
    constexpr size_t kUsableBytes = 8192;
    constexpr size_t kAlignment   = 4096;
    ScopedEnvVar     pin_mode("RTP_LLM_HOST_BLOCK_POOL_PIN_MODE", "memfd_register");

    AlignedHostMemory memory(kUsableBytes, kAlignment, "memfd registered pinned allocation test");
    ASSERT_NE(memory.data(), nullptr);
    EXPECT_TRUE(memory.isRegistered());
    EXPECT_EQ(memory.backingBytes(), kUsableBytes + kAlignment);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(memory.data()) % kAlignment, 0);
    memory.data()[0]                = 0x12;
    memory.data()[kUsableBytes - 1] = 0x34;
    EXPECT_EQ(memory.data()[0], 0x12);
    EXPECT_EQ(memory.data()[kUsableBytes - 1], 0x34);
}

TEST(AlignedHostMemoryTest, ChunkedRegistrationSupportsMultiChunkAsyncCopyWithinEachChunk) {
    if (!hostMemoryRegistrationSupported()) {
        GTEST_SKIP() << "host memory registration is not supported by this device backend";
    }
    if (!torch::cuda::is_available()) {
        GTEST_SKIP() << "CUDA device is not available";
    }
    ScopedEnvVar pin_mode("RTP_LLM_HOST_BLOCK_POOL_PIN_MODE", "register");
    constexpr size_t kMiB         = 1024ULL * 1024;
    constexpr size_t kUsableBytes = 12 * kMiB;
    constexpr size_t kAlignment   = 4096;
    constexpr size_t kChunkBytes  = 4 * kMiB;
    constexpr size_t kCopyBytes   = 4096;

    AlignedHostMemory memory(
        kUsableBytes, kAlignment, "chunked registered memory test", /*block_stride_bytes=*/0, kChunkBytes);
    ASSERT_NE(memory.data(), nullptr);
    EXPECT_TRUE(memory.isRegistered());
    EXPECT_EQ(memory.backingBytes(), kUsableBytes + kAlignment);

    auto gpu_buf = torch::empty({static_cast<int64_t>(kCopyBytes)},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));

    for (size_t chunk = 0; chunk < 3; ++chunk) {
        const size_t offset = chunk * kChunkBytes + 1024;
        for (size_t i = 0; i < kCopyBytes; ++i) {
            memory.data()[offset + i] = static_cast<uint8_t>((chunk * 53 + i * 131 + 17) & 0xFF);
        }

        auto src_cpu = torch::from_blob(memory.data() + offset,
                                        {static_cast<int64_t>(kCopyBytes)},
                                        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));

        gpu_buf.copy_(src_cpu, /*non_blocking=*/true);
        torch::cuda::synchronize();
        std::memset(memory.data() + offset, 0, kCopyBytes);
        src_cpu.copy_(gpu_buf, /*non_blocking=*/true);
        torch::cuda::synchronize();

        for (size_t i = 0; i < kCopyBytes; ++i) {
            ASSERT_EQ(memory.data()[offset + i], static_cast<uint8_t>((chunk * 53 + i * 131 + 17) & 0xFF))
                << "chunk " << chunk << " mismatch at byte " << i;
        }
    }
}

TEST(AlignedHostMemoryTest, BlockStrideAlignedChunkRegistrationNeverSplitsBlockAcrossChunks) {
    if (!hostMemoryRegistrationSupported()) {
        GTEST_SKIP() << "host memory registration is not supported by this device backend";
    }
    if (!torch::cuda::is_available()) {
        GTEST_SKIP() << "CUDA device is not available";
    }
    ScopedEnvVar pin_mode("RTP_LLM_HOST_BLOCK_POOL_PIN_MODE", "register");
    constexpr size_t kMiB           = 1024ULL * 1024;
    constexpr size_t kBlockStride   = 1536 * 1024;  // 1.5 MiB: intentionally does not divide 4 MiB.
    constexpr size_t kNumBlocks     = 8;
    constexpr size_t kUsableBytes   = kNumBlocks * kBlockStride;  // 12 MiB.
    constexpr size_t kAlignment     = 16;  // Intentionally < 4096 to exercise lcm(alignment, page_size).
    constexpr size_t kMaxChunkBytes = 4 * kMiB;  // Snaps chunk_step to 3 MiB (2 blocks per chunk).

    AlignedHostMemory memory(
        kUsableBytes, kAlignment, "block stride aligned chunked test", kBlockStride, kMaxChunkBytes);
    ASSERT_NE(memory.data(), nullptr);
    EXPECT_TRUE(memory.isRegistered());
    EXPECT_EQ(reinterpret_cast<uintptr_t>(memory.data()) % 4096, 0u);

    auto gpu_buf = torch::empty({static_cast<int64_t>(kBlockStride)},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));

    for (size_t b = 0; b < kNumBlocks; ++b) {
        uint8_t* block_ptr = memory.data() + b * kBlockStride;
        for (size_t i = 0; i < kBlockStride; ++i) {
            block_ptr[i] = static_cast<uint8_t>((b * 37 + i * 131 + 17) & 0xFF);
        }

        auto block_cpu = torch::from_blob(block_ptr,
                                          {static_cast<int64_t>(kBlockStride)},
                                          torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));

        gpu_buf.copy_(block_cpu, /*non_blocking=*/true);
        torch::cuda::synchronize();
        std::memset(block_ptr, 0, kBlockStride);
        block_cpu.copy_(gpu_buf, /*non_blocking=*/true);
        torch::cuda::synchronize();

        for (size_t i = 0; i < kBlockStride; ++i) {
            ASSERT_EQ(block_ptr[i], static_cast<uint8_t>((b * 37 + i * 131 + 17) & 0xFF))
                << "block " << b << " mismatch at byte " << i;
        }
    }
}

}  // namespace
}  // namespace rtp_llm
