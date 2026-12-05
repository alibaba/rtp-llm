#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/AlignedHostMemory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostMemoryRegistration.h"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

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

TEST(AlignedHostMemoryTest, BlockStrideAlignedChunkRegistrationNeverSplitsBlockAcrossChunks) {
    if (!hostMemoryRegistrationSupported() || !torch::cuda::is_available()) {
        GTEST_SKIP() << "registered host memory or CUDA device unavailable";
    }
    ScopedEnvVar     pin_mode("RTP_LLM_HOST_BLOCK_POOL_PIN_MODE", "register");
    constexpr size_t kMiB = 1024ULL * 1024, kStride = 1536 * 1024, kBlocks = 8;
    // alignment=16 (< page_size) + non-dividing 1.5 MiB stride must align to 4096 and snap chunks to 3 MiB.
    AlignedHostMemory memory(kBlocks * kStride, 16, "block stride chunked test", kStride, 4 * kMiB);
    ASSERT_NE(memory.data(), nullptr);
    EXPECT_TRUE(memory.isRegistered());
    EXPECT_EQ(reinterpret_cast<uintptr_t>(memory.data()) % 4096, 0u);
    auto gpu = torch::empty({static_cast<int64_t>(kStride)},
                            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    for (size_t b = 0; b < kBlocks; ++b) {
        const uint8_t pat = static_cast<uint8_t>((b * 37 + 17) & 0xFF);
        auto          cpu = torch::from_blob(memory.data() + b * kStride, {static_cast<int64_t>(kStride)}, torch::kUInt8);
        cpu.fill_(pat);
        gpu.copy_(cpu, /*non_blocking=*/true);
        torch::cuda::synchronize();
        cpu.zero_();
        cpu.copy_(gpu, /*non_blocking=*/true);
        torch::cuda::synchronize();
        EXPECT_TRUE(torch::equal(cpu, torch::full({static_cast<int64_t>(kStride)}, pat, torch::kUInt8)));
    }
}

}  // namespace
}  // namespace rtp_llm
