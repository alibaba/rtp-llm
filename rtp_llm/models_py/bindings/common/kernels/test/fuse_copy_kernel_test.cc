#include <gtest/gtest.h>
#include <algorithm>
#include <cstring>
#include <vector>

#if USING_CUDA
#include <cuda_runtime.h>
#elif USING_ROCM
#include <hip/hip_runtime.h>
#include "rtp_llm/models_py/bindings/rocm/cuda_shims.h"
#endif

#include "rtp_llm/models_py/bindings/common/kernels/fuse_copy_kernel.h"

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
namespace {

#define CUDA_CHECK(expr)                                                                                               \
    do {                                                                                                               \
        cudaError_t _e = (expr);                                                                                       \
        ASSERT_EQ(_e, cudaSuccess) << "CUDA error: " << cudaGetErrorString(_e);                                        \
    } while (0)

// Allocate device memory and copy host data to it.
template<typename T>
T* deviceAlloc(const std::vector<T>& host_data) {
    T* d_ptr = nullptr;
    EXPECT_EQ(cudaMalloc(&d_ptr, host_data.size() * sizeof(T)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d_ptr, host_data.data(), host_data.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    return d_ptr;
}

// Allocate zero-initialised device memory.
template<typename T>
T* deviceAllocZero(size_t n) {
    T* d_ptr = nullptr;
    EXPECT_EQ(cudaMalloc(&d_ptr, n * sizeof(T)), cudaSuccess);
    EXPECT_EQ(cudaMemset(d_ptr, 0, n * sizeof(T)), cudaSuccess);
    return d_ptr;
}

// Copy device data back to a host vector.
template<typename T>
std::vector<T> deviceToHost(const T* d_ptr, size_t n) {
    std::vector<T> host(n);
    EXPECT_EQ(cudaMemcpy(host.data(), d_ptr, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    return host;
}

// Allocate page-locked (pinned) host memory and fill it with the given data.
// With UVA the returned pointer is directly dereferenceable from a CUDA kernel,
// so it can be passed straight into FusedD2DCopyParams as a source pointer.
template<typename T>
T* pinnedHostAlloc(const std::vector<T>& host_data) {
    T* h_pinned = nullptr;
    EXPECT_EQ(cudaHostAlloc(&h_pinned, host_data.size() * sizeof(T), cudaHostAllocMapped), cudaSuccess);
    std::memcpy(h_pinned, host_data.data(), host_data.size() * sizeof(T));
    return h_pinned;
}

}  // namespace

// ---------------------------------------------------------------------------
// FusedCopy tests (invokeFusedCopy)
// ---------------------------------------------------------------------------

class FusedCopyTest: public ::testing::Test {
protected:
    cudaStream_t stream_{};

    void SetUp() override {
        CUDA_CHECK(cudaStreamCreate(&stream_));
    }
    void TearDown() override {
        cudaStreamDestroy(stream_);
    }
};

// num_copies == 0 should be a no-op; ensure no crash.
TEST_F(FusedCopyTest, ZeroCopies) {
    rtp_llm::FusedD2DCopyParams params;
    rtp_llm::invokeFusedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// Single aligned copy (16-byte vectorised fast path).
TEST_F(FusedCopyTest, SingleAlignedCopy) {
    constexpr size_t     N = 1024;  // 1024 bytes, 16-byte aligned
    std::vector<uint8_t> host_src(N);
    for (size_t i = 0; i < N; ++i)
        host_src[i] = static_cast<uint8_t>(i & 0xFF);

    uint8_t* d_src = deviceAlloc(host_src);
    uint8_t* d_dst = deviceAllocZero<uint8_t>(N);

    rtp_llm::FusedD2DCopyParams params;
    params.add(d_src, d_dst, N);

    rtp_llm::invokeFusedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto result = deviceToHost(d_dst, N);
    for (size_t i = 0; i < N; ++i)
        ASSERT_EQ(result[i], host_src[i]) << "mismatch at byte " << i;

    cudaFree(d_src);
    cudaFree(d_dst);
}

// Unaligned copy: shift dst by 1 byte so the slow (byte-by-byte) path triggers.
TEST_F(FusedCopyTest, UnalignedDstCopy) {
    constexpr size_t N = 128;

    std::vector<uint8_t> host_src(N);
    for (size_t i = 0; i < N; ++i)
        host_src[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);

    // Allocate a buffer that is 1 byte larger, then offset dst by 1 to break alignment.
    uint8_t* d_src      = deviceAlloc(host_src);
    uint8_t* d_dst_base = deviceAllocZero<uint8_t>(N + 1);
    uint8_t* d_dst      = d_dst_base + 1;  // unaligned

    rtp_llm::FusedD2DCopyParams params;
    params.add(d_src, d_dst, N);

    rtp_llm::invokeFusedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto result = deviceToHost(d_dst, N);
    for (size_t i = 0; i < N; ++i)
        ASSERT_EQ(result[i], host_src[i]) << "mismatch at byte " << i;

    cudaFree(d_src);
    cudaFree(d_dst_base);
}

// Copy where size is not a multiple of 16 — exercises the remainder loop.
TEST_F(FusedCopyTest, NonMultipleOf16Size) {
    constexpr size_t N = 37;  // deliberately not a multiple of 16

    std::vector<uint8_t> host_src(N);
    for (size_t i = 0; i < N; ++i)
        host_src[i] = static_cast<uint8_t>(i);

    uint8_t* d_src = deviceAlloc(host_src);
    uint8_t* d_dst = deviceAllocZero<uint8_t>(N);

    rtp_llm::FusedD2DCopyParams params;
    params.add(d_src, d_dst, N);

    rtp_llm::invokeFusedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto result = deviceToHost(d_dst, N);
    for (size_t i = 0; i < N; ++i)
        ASSERT_EQ(result[i], host_src[i]) << "mismatch at byte " << i;

    cudaFree(d_src);
    cudaFree(d_dst);
}

// Multiple copies batched into one kernel launch.
TEST_F(FusedCopyTest, MultipleCopies) {
    const std::vector<size_t> sizes = {64, 128, 256, 512};

    std::vector<std::vector<uint8_t>> host_srcs(sizes.size());
    std::vector<uint8_t*>             d_srcs(sizes.size());
    std::vector<uint8_t*>             d_dsts(sizes.size());

    for (size_t c = 0; c < sizes.size(); ++c) {
        host_srcs[c].resize(sizes[c]);
        for (size_t i = 0; i < sizes[c]; ++i)
            host_srcs[c][i] = static_cast<uint8_t>((c * 13 + i) & 0xFF);
        d_srcs[c] = deviceAlloc(host_srcs[c]);
        d_dsts[c] = deviceAllocZero<uint8_t>(sizes[c]);
    }

    rtp_llm::FusedD2DCopyParams params;
    for (size_t c = 0; c < sizes.size(); ++c)
        params.add(d_srcs[c], d_dsts[c], sizes[c]);

    rtp_llm::invokeFusedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    for (size_t c = 0; c < sizes.size(); ++c) {
        auto result = deviceToHost(d_dsts[c], sizes[c]);
        for (size_t i = 0; i < sizes[c]; ++i)
            ASSERT_EQ(result[i], host_srcs[c][i]) << "copy " << c << " mismatch at byte " << i;
    }

    for (size_t c = 0; c < sizes.size(); ++c) {
        cudaFree(d_srcs[c]);
        cudaFree(d_dsts[c]);
    }
}

// Fill MAX_FUSED_D2D_COPIES copies to stress the capacity limit.
TEST_F(FusedCopyTest, MaxFusedCopies) {
    constexpr size_t N = 256;

    std::vector<std::vector<uint8_t>> host_srcs(rtp_llm::MAX_FUSED_D2D_COPIES);
    std::vector<uint8_t*>             d_srcs(rtp_llm::MAX_FUSED_D2D_COPIES);
    std::vector<uint8_t*>             d_dsts(rtp_llm::MAX_FUSED_D2D_COPIES);

    for (int c = 0; c < rtp_llm::MAX_FUSED_D2D_COPIES; ++c) {
        host_srcs[c].resize(N);
        for (size_t i = 0; i < N; ++i)
            host_srcs[c][i] = static_cast<uint8_t>((c * 17 + i) & 0xFF);
        d_srcs[c] = deviceAlloc(host_srcs[c]);
        d_dsts[c] = deviceAllocZero<uint8_t>(N);
    }

    rtp_llm::FusedD2DCopyParams params;
    for (int c = 0; c < rtp_llm::MAX_FUSED_D2D_COPIES; ++c)
        params.add(d_srcs[c], d_dsts[c], N);

    rtp_llm::invokeFusedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    for (int c = 0; c < rtp_llm::MAX_FUSED_D2D_COPIES; ++c) {
        auto result = deviceToHost(d_dsts[c], N);
        for (size_t i = 0; i < N; ++i)
            ASSERT_EQ(result[i], host_srcs[c][i]) << "copy " << c << " mismatch at byte " << i;
    }

    for (int c = 0; c < rtp_llm::MAX_FUSED_D2D_COPIES; ++c) {
        cudaFree(d_srcs[c]);
        cudaFree(d_dsts[c]);
    }
}

// Copy from page-locked (pinned) host memory directly into device memory.
// The kernel dereferences the source pointer on the GPU, so this exercises
// the UVA path where pinned host memory is reachable from a CUDA kernel.
TEST_F(FusedCopyTest, PinnedHostToDeviceCopy) {
    constexpr size_t     N = 1024;  // 16-byte aligned, hits the vectorised fast path
    std::vector<uint8_t> host_src(N);
    for (size_t i = 0; i < N; ++i)
        host_src[i] = static_cast<uint8_t>((i * 5 + 1) & 0xFF);

    uint8_t* h_src_pinned = pinnedHostAlloc(host_src);
    uint8_t* d_dst        = deviceAllocZero<uint8_t>(N);

    rtp_llm::FusedD2DCopyParams params;
    params.add(h_src_pinned, d_dst, N);

    rtp_llm::invokeFusedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto result = deviceToHost(d_dst, N);
    for (size_t i = 0; i < N; ++i)
        ASSERT_EQ(result[i], host_src[i]) << "mismatch at byte " << i;

    cudaFreeHost(h_src_pinned);
    cudaFree(d_dst);
}

// Mixed sources in a single fused launch: some copies read from pinned host
// memory, others from device memory. This is the realistic batched scenario.
TEST_F(FusedCopyTest, MixedPinnedAndDeviceSrc) {
    constexpr size_t N = 512;

    std::vector<uint8_t> host_a(N), host_b(N);
    for (size_t i = 0; i < N; ++i) {
        host_a[i] = static_cast<uint8_t>((i + 11) & 0xFF);
        host_b[i] = static_cast<uint8_t>((i * 3 + 7) & 0xFF);
    }

    uint8_t* h_src_pinned = pinnedHostAlloc(host_a);  // pinned host source
    uint8_t* d_src_dev    = deviceAlloc(host_b);      // device source
    uint8_t* d_dst_a      = deviceAllocZero<uint8_t>(N);
    uint8_t* d_dst_b      = deviceAllocZero<uint8_t>(N);

    rtp_llm::FusedD2DCopyParams params;
    params.add(h_src_pinned, d_dst_a, N);
    params.add(d_src_dev, d_dst_b, N);

    rtp_llm::invokeFusedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto result_a = deviceToHost(d_dst_a, N);
    auto result_b = deviceToHost(d_dst_b, N);
    for (size_t i = 0; i < N; ++i) {
        ASSERT_EQ(result_a[i], host_a[i]) << "pinned-src mismatch at byte " << i;
        ASSERT_EQ(result_b[i], host_b[i]) << "device-src mismatch at byte " << i;
    }

    cudaFreeHost(h_src_pinned);
    cudaFree(d_src_dev);
    cudaFree(d_dst_a);
    cudaFree(d_dst_b);
}

// ---------------------------------------------------------------------------
// FusedStridedCopy tests (invokeFusedStridedCopy)
// ---------------------------------------------------------------------------

// Exercise the 512-block launch cap beside tiny metadata. Cover the
// bulk launch, vector tail, unaligned metadata, and fresh data on graph replay.
TEST_F(FusedCopyTest, LargeMixedCopiesGraphLiveInputs) {
    constexpr size_t large_bytes = 32 * 1024 * 1024 + 7;
    constexpr size_t small_bytes = 17;
    uint8_t *        large_src = nullptr, *large_dst = nullptr, *small_src = nullptr, *small_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&large_src, large_bytes));
    CUDA_CHECK(cudaMalloc(&large_dst, large_bytes));
    CUDA_CHECK(cudaMalloc(&small_src, small_bytes + 2));
    CUDA_CHECK(cudaMalloc(&small_dst, small_bytes + 4));
    rtp_llm::FusedD2DCopyParams params;
    params.add(large_src, large_dst, large_bytes);
    params.add(small_src + 1, small_dst + 3, small_bytes);
    CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    rtp_llm::invokeFusedCopy(params, stream_);
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
    cudaGraphExec_t replay = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
    for (int value : {39, 83, 197}) {
        CUDA_CHECK(cudaMemsetAsync(large_src, value, large_bytes, stream_));
        CUDA_CHECK(cudaMemsetAsync(small_src, value + 1, small_bytes + 2, stream_));
        CUDA_CHECK(cudaMemsetAsync(small_dst, 0, small_bytes + 4, stream_));
        CUDA_CHECK(cudaGraphLaunch(replay, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        const auto large = deviceToHost(large_dst, large_bytes);
        EXPECT_EQ(std::count(large.begin(), large.end(), static_cast<uint8_t>(value)), large_bytes);
        const auto small = deviceToHost(small_dst, small_bytes + 4);
        EXPECT_EQ(std::count(small.begin() + 3, small.end(), static_cast<uint8_t>(value + 1)), small_bytes);
        EXPECT_EQ(small[0], 0);
        EXPECT_EQ(small[1], 0);
        EXPECT_EQ(small[2], 0);
    }
    CUDA_CHECK(cudaGraphExecDestroy(replay));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaFree(large_src));
    CUDA_CHECK(cudaFree(large_dst));
    CUDA_CHECK(cudaFree(small_src));
    CUDA_CHECK(cudaFree(small_dst));
}

class FusedStridedCopyTest: public ::testing::Test {
protected:
    cudaStream_t stream_{};

    void SetUp() override {
        CUDA_CHECK(cudaStreamCreate(&stream_));
    }
    void TearDown() override {
        cudaStreamDestroy(stream_);
    }
};

// num_copies == 0 should be a no-op.
TEST_F(FusedStridedCopyTest, ZeroCopies) {
    rtp_llm::FusedStridedCopyParams params;
    rtp_llm::invokeFusedStridedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// Basic strided copy: src_stride > row_bytes (skip padding bytes in source).
// Layout: src has rows of src_stride bytes, only row_bytes are valid data.
//         dst is compact (dst_stride == row_bytes).
TEST_F(FusedStridedCopyTest, SingleStridedCopy) {
    constexpr size_t NROWS      = 8;
    constexpr size_t ROW_BYTES  = 32;
    constexpr size_t SRC_STRIDE = 64;         // each source row is 64 bytes wide
    constexpr size_t DST_STRIDE = ROW_BYTES;  // compact destination

    std::vector<uint8_t> host_src(NROWS * SRC_STRIDE, 0xAB);
    // Fill only the valid data region.
    for (size_t r = 0; r < NROWS; ++r)
        for (size_t b = 0; b < ROW_BYTES; ++b)
            host_src[r * SRC_STRIDE + b] = static_cast<uint8_t>((r * ROW_BYTES + b) & 0xFF);

    uint8_t* d_src = deviceAlloc(host_src);
    uint8_t* d_dst = deviceAllocZero<uint8_t>(NROWS * DST_STRIDE);

    rtp_llm::FusedStridedCopyParams params;
    params.add(d_src, d_dst, NROWS, ROW_BYTES, SRC_STRIDE, DST_STRIDE);

    rtp_llm::invokeFusedStridedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto result = deviceToHost(d_dst, NROWS * DST_STRIDE);
    for (size_t r = 0; r < NROWS; ++r)
        for (size_t b = 0; b < ROW_BYTES; ++b)
            ASSERT_EQ(result[r * DST_STRIDE + b], host_src[r * SRC_STRIDE + b]) << "row " << r << " col " << b;

    cudaFree(d_src);
    cudaFree(d_dst);
}

// Compact-to-strided copy: dst has a larger stride than row_bytes.
TEST_F(FusedStridedCopyTest, CompactToStrided) {
    constexpr size_t NROWS      = 4;
    constexpr size_t ROW_BYTES  = 16;
    constexpr size_t SRC_STRIDE = ROW_BYTES;  // compact source
    constexpr size_t DST_STRIDE = 48;         // padded destination

    std::vector<uint8_t> host_src(NROWS * SRC_STRIDE);
    for (size_t i = 0; i < host_src.size(); ++i)
        host_src[i] = static_cast<uint8_t>(i & 0xFF);

    uint8_t* d_src = deviceAlloc(host_src);
    uint8_t* d_dst = deviceAllocZero<uint8_t>(NROWS * DST_STRIDE);

    rtp_llm::FusedStridedCopyParams params;
    params.add(d_src, d_dst, NROWS, ROW_BYTES, SRC_STRIDE, DST_STRIDE);

    rtp_llm::invokeFusedStridedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto result = deviceToHost(d_dst, NROWS * DST_STRIDE);
    for (size_t r = 0; r < NROWS; ++r)
        for (size_t b = 0; b < ROW_BYTES; ++b)
            ASSERT_EQ(result[r * DST_STRIDE + b], host_src[r * SRC_STRIDE + b]) << "row " << r << " col " << b;

    cudaFree(d_src);
    cudaFree(d_dst);
}

// Multiple strided copies in one launch.
TEST_F(FusedStridedCopyTest, MultipleStridedCopies) {
    struct CopySpec {
        size_t nrows, row_bytes, src_stride, dst_stride;
    };
    const std::vector<CopySpec> specs = {
        {4, 16, 32, 16},
        {8, 32, 64, 32},
        {2, 64, 128, 64},
    };

    std::vector<std::vector<uint8_t>> host_srcs(specs.size());
    std::vector<uint8_t*>             d_srcs(specs.size());
    std::vector<uint8_t*>             d_dsts(specs.size());

    for (size_t c = 0; c < specs.size(); ++c) {
        const auto& s = specs[c];
        host_srcs[c].resize(s.nrows * s.src_stride, 0);
        for (size_t r = 0; r < s.nrows; ++r)
            for (size_t b = 0; b < s.row_bytes; ++b)
                host_srcs[c][r * s.src_stride + b] = static_cast<uint8_t>((c * 31 + r * s.row_bytes + b) & 0xFF);

        d_srcs[c] = deviceAlloc(host_srcs[c]);
        d_dsts[c] = deviceAllocZero<uint8_t>(s.nrows * s.dst_stride);
    }

    rtp_llm::FusedStridedCopyParams params;
    for (size_t c = 0; c < specs.size(); ++c) {
        const auto& s = specs[c];
        params.add(d_srcs[c], d_dsts[c], s.nrows, s.row_bytes, s.src_stride, s.dst_stride);
    }

    rtp_llm::invokeFusedStridedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    for (size_t c = 0; c < specs.size(); ++c) {
        const auto& s      = specs[c];
        auto        result = deviceToHost(d_dsts[c], s.nrows * s.dst_stride);
        for (size_t r = 0; r < s.nrows; ++r)
            for (size_t b = 0; b < s.row_bytes; ++b)
                ASSERT_EQ(result[r * s.dst_stride + b], host_srcs[c][r * s.src_stride + b])
                    << "copy " << c << " row " << r << " col " << b;
    }

    for (size_t c = 0; c < specs.size(); ++c) {
        cudaFree(d_srcs[c]);
        cudaFree(d_dsts[c]);
    }
}

// Rows crossing a copy tile must preserve each destination row's padding.
// Include both aligned vector copies and an unaligned byte-copy fallback.
TEST_F(FusedStridedCopyTest, WideRowsWithTailAndPadding) {
    struct CopySpec {
        size_t rows, row_bytes, src_stride, dst_stride, src_offset, dst_offset;
    };
    const std::vector<CopySpec> specs = {
        {73, 16393, 16416, 16432, 0, 0},
        {3, 16385, 16401, 16405, 1, 3},
    };
    std::vector<uint8_t*>             src_device(specs.size());
    std::vector<uint8_t*>             dst_device(specs.size());
    std::vector<std::vector<uint8_t>> expected(specs.size());
    rtp_llm::FusedStridedCopyParams   params;

    for (size_t c = 0; c < specs.size(); ++c) {
        const auto&          s = specs[c];
        std::vector<uint8_t> src(s.src_offset + s.rows * s.src_stride);
        for (size_t i = 0; i < src.size(); ++i)
            src[i] = static_cast<uint8_t>((i * 37 + c) & 0xFF);
        expected[c].assign(s.dst_offset + s.rows * s.dst_stride, 0xA5);
        for (size_t row = 0; row < s.rows; ++row)
            std::memcpy(expected[c].data() + s.dst_offset + row * s.dst_stride,
                        src.data() + s.src_offset + row * s.src_stride,
                        s.row_bytes);
        std::vector<uint8_t> dst(expected[c].size(), 0xA5);
        src_device[c] = deviceAlloc(src);
        dst_device[c] = deviceAlloc(dst);
        params.add(src_device[c] + s.src_offset,
                   dst_device[c] + s.dst_offset,
                   s.rows,
                   s.row_bytes,
                   s.src_stride,
                   s.dst_stride);
    }

    rtp_llm::invokeFusedStridedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (size_t c = 0; c < specs.size(); ++c) {
        EXPECT_EQ(deviceToHost(dst_device[c], expected[c].size()), expected[c]) << "copy " << c;
        cudaFree(src_device[c]);
        cudaFree(dst_device[c]);
    }
}

// Single-row strided copy (edge case: nrows == 1).
TEST_F(FusedStridedCopyTest, SingleRowCopy) {
    constexpr size_t NROWS      = 1;
    constexpr size_t ROW_BYTES  = 100;
    constexpr size_t SRC_STRIDE = 256;
    constexpr size_t DST_STRIDE = ROW_BYTES;

    std::vector<uint8_t> host_src(NROWS * SRC_STRIDE, 0);
    for (size_t b = 0; b < ROW_BYTES; ++b)
        host_src[b] = static_cast<uint8_t>(b & 0xFF);

    uint8_t* d_src = deviceAlloc(host_src);
    uint8_t* d_dst = deviceAllocZero<uint8_t>(NROWS * DST_STRIDE);

    rtp_llm::FusedStridedCopyParams params;
    params.add(d_src, d_dst, NROWS, ROW_BYTES, SRC_STRIDE, DST_STRIDE);

    rtp_llm::invokeFusedStridedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto result = deviceToHost(d_dst, NROWS * DST_STRIDE);
    for (size_t b = 0; b < ROW_BYTES; ++b)
        ASSERT_EQ(result[b], host_src[b]) << "mismatch at byte " << b;

    cudaFree(d_src);
    cudaFree(d_dst);
}

// Strided copy from pinned host memory directly into device memory.
TEST_F(FusedStridedCopyTest, PinnedHostToDeviceCopy) {
    constexpr size_t NROWS      = 8;
    constexpr size_t ROW_BYTES  = 32;
    constexpr size_t SRC_STRIDE = 64;         // pinned source has padding per row
    constexpr size_t DST_STRIDE = ROW_BYTES;  // compact device destination

    std::vector<uint8_t> host_src(NROWS * SRC_STRIDE, 0xCD);
    for (size_t r = 0; r < NROWS; ++r)
        for (size_t b = 0; b < ROW_BYTES; ++b)
            host_src[r * SRC_STRIDE + b] = static_cast<uint8_t>((r * ROW_BYTES + b * 2) & 0xFF);

    uint8_t* h_src_pinned = pinnedHostAlloc(host_src);
    uint8_t* d_dst        = deviceAllocZero<uint8_t>(NROWS * DST_STRIDE);

    rtp_llm::FusedStridedCopyParams params;
    params.add(h_src_pinned, d_dst, NROWS, ROW_BYTES, SRC_STRIDE, DST_STRIDE);

    rtp_llm::invokeFusedStridedCopy(params, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto result = deviceToHost(d_dst, NROWS * DST_STRIDE);
    for (size_t r = 0; r < NROWS; ++r)
        for (size_t b = 0; b < ROW_BYTES; ++b)
            ASSERT_EQ(result[r * DST_STRIDE + b], host_src[r * SRC_STRIDE + b]) << "row " << r << " col " << b;

    cudaFreeHost(h_src_pinned);
    cudaFree(d_dst);
}

// Check vector alignment, byte tails, empty rows, and untouched destination padding.
TEST_F(FusedStridedCopyTest, AlignmentAndTailPreservePadding) {
    for (size_t offset : {0u, 1u, 4u}) {
        for (size_t width : {0u, 1u, 15u, 16u, 17u, 1096u, 16385u}) {
            const size_t         rows = 11, src_stride = width + 23, dst_stride = width + 31;
            std::vector<uint8_t> source(offset + rows * src_stride);
            std::vector<uint8_t> expected(offset + rows * dst_stride, 0xA5);
            for (size_t i = 0; i < source.size(); ++i)
                source[i] = (i * 17 + 3) & 0xFF;
            for (size_t row = 0; row < rows; ++row)
                std::memcpy(
                    expected.data() + offset + row * dst_stride, source.data() + offset + row * src_stride, width);
            auto*                           src = deviceAlloc(source);
            auto*                           dst = deviceAlloc(std::vector<uint8_t>(expected.size(), 0xA5));
            rtp_llm::FusedStridedCopyParams params;
            params.add(src + offset, dst + offset, rows, width, src_stride, dst_stride);
            rtp_llm::invokeFusedStridedCopy(params, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            EXPECT_EQ(deviceToHost(dst, expected.size()), expected) << "offset=" << offset << " width=" << width;
            cudaFree(src);
            cudaFree(dst);
        }
    }
}

TEST_F(FusedStridedCopyTest, AddWithZeroPadVectorized16And4) {
    for (const auto& [src_cols, dst_cols] : std::vector<std::pair<size_t, size_t>>{{16, 64}, {5, 19}}) {
        constexpr size_t SRC_ROWS = 3, DST_ROWS = 7;
        std::vector<int32_t> host_src(SRC_ROWS * src_cols);
        for (size_t i = 0; i < host_src.size(); ++i) {
            host_src[i] = static_cast<int32_t>(100 + i);
        }
        int32_t* d_src = deviceAlloc(host_src);
        int32_t* d_dst = deviceAlloc(std::vector<int32_t>(DST_ROWS * dst_cols, 0x5A5A5A5A));
        rtp_llm::FusedStridedCopyParams params;
        params.addWithZeroPad(d_src, d_dst, SRC_ROWS, src_cols * 4, src_cols * 4, DST_ROWS, dst_cols * 4, dst_cols * 4);
        rtp_llm::invokeFusedStridedCopy(params, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        auto result = deviceToHost(d_dst, DST_ROWS * dst_cols);
        for (size_t r = 0; r < DST_ROWS; ++r) {
            for (size_t c = 0; c < dst_cols; ++c) {
                ASSERT_EQ(result[r * dst_cols + c], (r < SRC_ROWS && c < src_cols) ? host_src[r * src_cols + c] : 0);
            }
        }
        cudaFree(d_src);
        cudaFree(d_dst);
    }
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
