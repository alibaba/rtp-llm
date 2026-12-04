#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"

namespace rtp_llm {

class DistributedArgmaxCudaTest: public DeviceTestBase {};

namespace {

void runDistributedArgmaxCase(at::ScalarType              dtype,
                              int64_t                     tp_size,
                              int64_t                     batch_size,
                              int64_t                     padded_local_vocab,
                              const std::vector<int64_t>& vocab_limits,
                              const std::vector<int64_t>& vocab_offsets) {
    cudaStream_t stream            = at::cuda::getDefaultCUDAStream().stream();
    const auto   opts_i            = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    int64_t      total_valid_vocab = 0;
    for (int64_t lim : vocab_limits) {
        if (lim > 0) {
            total_valid_vocab += lim;
        }
    }
    torch::Tensor cpu_full_f32 = torch::full({batch_size, std::max<int64_t>(total_valid_vocab, 1)}, -10.0f, torch::kFloat32);
    if (batch_size >= 1 && total_valid_vocab > 10) {
        cpu_full_f32[0].fill_(-12.5f);
        cpu_full_f32[0][total_valid_vocab - 3] = -2.0f;
    }
    if (batch_size >= 2 && tp_size >= 3 && vocab_limits[0] > 7 && vocab_limits[2] > 11) {
        cpu_full_f32[1].fill_(-1.0f);
        cpu_full_f32[1][vocab_offsets[0] + 7]  = 5.5f;
        cpu_full_f32[1][vocab_offsets[2] + 11] = 5.5f;
    }
    if (batch_size >= 3 && tp_size >= 2 && vocab_limits[1] > 500) {
        cpu_full_f32[2][vocab_offsets[1] + 500] = 42.0f;
    }
    for (int64_t r = 3; r < batch_size; ++r) {
        cpu_full_f32[r][(r * 7919) % std::max<int64_t>(total_valid_vocab, 1)] = 17.25f;
    }
    torch::Tensor expected = cpu_full_f32.to(dtype).to(torch::kFloat32).argmax(1).to(torch::kInt32).contiguous();
    torch::Tensor gathered = torch::empty({tp_size * 2, batch_size}, opts_i);
    torch::Tensor ws       = torch::empty({2, batch_size, 64}, opts_i);
    for (int64_t r = 0; r < tp_size; ++r) {
        torch::Tensor shard_cpu = torch::full({batch_size, padded_local_vocab}, 9999.0f, torch::kFloat32);
        if (vocab_limits[r] > 0) {
            shard_cpu.narrow(1, 0, vocab_limits[r]).copy_(cpu_full_f32.narrow(1, vocab_offsets[r], vocab_limits[r]));
        }
        auto packed_r = gathered.narrow(0, r * 2, 2);
        invokeFastArgmaxWithValInto(
            shard_cpu.to(dtype).to(torch::kCUDA), vocab_limits[r], vocab_offsets[r], packed_r, ws, stream);
    }
    torch::Tensor out_tokens = torch::empty({batch_size, 1}, opts_i);
    invokeReducePackedArgmaxInt32Into(gathered, tp_size, batch_size, out_tokens, stream);
    cudaStreamSynchronize(stream);
    torch::Tensor got_cpu = out_tokens.view({batch_size}).to(torch::kCPU);
    for (int64_t r = 0; r < batch_size; ++r) {
        EXPECT_EQ(got_cpu[r].item<int32_t>(), expected[r].item<int32_t>()) << "row=" << r << " dtype=" << dtype;
    }
}

}  // namespace

TEST_F(DistributedArgmaxCudaTest, Stage1AndStage2ParityAcrossDtypesAndEmptyShard) {
    const std::vector<int64_t> limits  = {62144, 62144, 62012, 0};
    const std::vector<int64_t> offsets = {0, 62144, 124288, 186300};
    for (auto dtype : {torch::kBFloat16, torch::kHalf, torch::kFloat32}) {
        runDistributedArgmaxCase(dtype, 4, 8, 62144, limits, offsets);
    }
}

TEST_F(DistributedArgmaxCudaTest, Stage2AppliesD2tMapAndCudaGraphReplay) {
    cudaStream_t capture_stream;
    ASSERT_EQ(cudaStreamCreate(&capture_stream), cudaSuccess);
    constexpr int64_t tp_size = 2, batch_size = 4, padded_local_vocab = 1024;
    const auto opts_f = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    const auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto shard0 = torch::zeros({batch_size, padded_local_vocab}, opts_f), shard1 = torch::zeros({batch_size, padded_local_vocab}, opts_f);
    auto gathered = torch::empty({tp_size * 2, batch_size}, opts_i), ws = torch::empty({2, batch_size, 64}, opts_i);
    auto out_tok  = torch::empty({batch_size, 1}, opts_i);
    std::vector<int64_t> d2t_host(2048);
    for (size_t i = 0; i < d2t_host.size(); ++i) {
        d2t_host[i] = static_cast<int64_t>(10000 + i * 3);
    }
    torch::Tensor d2t_gpu = torch::from_blob(d2t_host.data(), {2048}, torch::kInt64).clone().to(torch::kCUDA);
    auto run_graph_body   = [&]() {
        auto packed0 = gathered.narrow(0, 0, 2);
        auto packed1 = gathered.narrow(0, 2, 2);
        invokeFastArgmaxWithValInto(shard0, 1000, 0, packed0, ws, capture_stream);
        invokeFastArgmaxWithValInto(shard1, 1000, 1000, packed1, ws, capture_stream);
        invokeReducePackedArgmaxInt32Into(
            gathered, tp_size, batch_size, out_tok, capture_stream, d2t_gpu.data_ptr<int64_t>(), d2t_gpu.numel());
    };
    run_graph_body();
    ASSERT_EQ(cudaStreamSynchronize(capture_stream), cudaSuccess);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeGlobal), cudaSuccess);
    run_graph_body();
    ASSERT_EQ(cudaStreamEndCapture(capture_stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
    for (int iter = 0; iter < 50; ++iter) {
        shard0.zero_(); shard1.zero_();
        shard0.narrow(1, 1000, 24).fill_(50.0f); shard1.narrow(1, 1000, 24).fill_(50.0f);
        std::vector<int64_t> expected_draft(batch_size);
        for (int64_t r = 0; r < batch_size; ++r) {
            const int64_t g_idx = (r * 311 + iter * 17) % 2000;
            (g_idx < 1000 ? shard0[r][g_idx] : shard1[r][g_idx - 1000]) = 8.0f + static_cast<float>(iter % 5);
            expected_draft[r] = g_idx;
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, capture_stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(capture_stream), cudaSuccess);
        torch::Tensor got = out_tok.view({batch_size}).to(torch::kCPU);
        for (int64_t r = 0; r < batch_size; ++r) {
            EXPECT_EQ(got[r].item<int32_t>(), static_cast<int32_t>(d2t_host[expected_draft[r]]));
        }
    }
    ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(capture_stream), cudaSuccess);
}

}  // namespace rtp_llm
