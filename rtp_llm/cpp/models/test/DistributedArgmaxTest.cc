#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "rtp_llm/cpp/cuda_graph/cuda_graph_base.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"

namespace rtp_llm {

class DistributedArgmaxTest: public EngineBaseTest {};
class DistributedArgmaxCudaTest: public DeviceTestBase {};

namespace {

#if USING_CUDA
bool dummyNvlinkArgmaxGather(const int32_t*, int32_t*, int64_t, int64_t, cudaStream_t) {
    return true;
}
#endif

int32_t floatAsInt32Bits(float v) {
    int32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

float int32BitsAsFloat(int32_t bits) {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

bool isBetterCandidateHost(float cand_val, int32_t cand_idx, float best_val, int32_t best_idx) {
    if (cand_idx == INT32_MAX) {
        return false;
    }
    if (best_idx == INT32_MAX) {
        return true;
    }
    const bool cand_nan = std::isnan(cand_val);
    const bool best_nan = std::isnan(best_val);
    if (cand_nan != best_nan) {
        return cand_nan;
    }
    if (cand_nan && best_nan) {
        return cand_idx < best_idx;
    }
    return (cand_val > best_val) || (cand_val == best_val && cand_idx < best_idx);
}

void runDistributedArgmaxCase(at::ScalarType              dtype,
                              int64_t                     tp_size,
                              int64_t                     batch_size,
                              int64_t                     padded_local_vocab,
                              const std::vector<int64_t>& vocab_limits,
                              const std::vector<int64_t>& vocab_offsets) {
    cudaStream_t stream = at::cuda::getDefaultCUDAStream().stream();
    const auto   opts_i = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    // Construct full logits in FP32 with padded tail columns containing trap values so vocab_limit masking is verified.
    int64_t total_valid_vocab = 0;
    for (int64_t lim : vocab_limits) {
        if (lim > 0) {
            total_valid_vocab += lim;
        }
    }

    torch::Tensor cpu_full_f32 =
        torch::full({batch_size, std::max<int64_t>(total_valid_vocab, 1)}, -10.0f, torch::kFloat32);

    // Row 0: clear unique max inside last valid shard (with negative logits)
    if (batch_size >= 1 && total_valid_vocab > 10) {
        cpu_full_f32[0].fill_(-12.5f);
        cpu_full_f32[0][total_valid_vocab - 3] = -2.0f;
    }
    // Row 1: exact cross-shard tie between shard 0 col 7 and shard 2 col 11 -> shard 0 wins
    if (batch_size >= 2 && tp_size >= 3 && vocab_limits[0] > 7 && vocab_limits[2] > 11) {
        cpu_full_f32[1].fill_(-1.0f);
        cpu_full_f32[1][vocab_offsets[0] + 7]  = 5.5f;
        cpu_full_f32[1][vocab_offsets[2] + 11] = 5.5f;
    }
    // Row 2: large positive spike in middle of shard 1
    if (batch_size >= 3 && tp_size >= 2 && vocab_limits[1] > 500) {
        cpu_full_f32[2][vocab_offsets[1] + 500] = 42.0f;
    }
    // Remaining rows: deterministic placement so exact argmax is verifiable
    for (int64_t r = 3; r < batch_size; ++r) {
        const int64_t target_col     = (r * 7919) % std::max<int64_t>(total_valid_vocab, 1);
        cpu_full_f32[r][target_col] = 17.25f;
    }

    torch::Tensor expected =
        cpu_full_f32.to(dtype).to(torch::kFloat32).argmax(/*dim=*/1).to(torch::kInt32).contiguous();

    torch::Tensor gathered = torch::empty({tp_size * 2, batch_size}, opts_i);
    torch::Tensor ws       = torch::empty({2, batch_size, 64}, opts_i);

    for (int64_t r = 0; r < tp_size; ++r) {
        torch::Tensor shard_cpu = torch::full({batch_size, padded_local_vocab}, 9999.0f, torch::kFloat32);
        if (vocab_limits[r] > 0) {
            shard_cpu.narrow(1, 0, vocab_limits[r])
                .copy_(cpu_full_f32.narrow(1, vocab_offsets[r], vocab_limits[r]));
        }
        torch::Tensor shard_gpu = shard_cpu.to(dtype).to(torch::kCUDA);
        torch::Tensor out_local = gathered.narrow(0, r * 2, 2);
        invokeFastArgmaxWithValInto(shard_gpu, vocab_limits[r], vocab_offsets[r], out_local, ws, stream);
    }

    torch::Tensor out_tokens = torch::empty({batch_size, 1}, opts_i);
    invokeReducePackedArgmaxInt32Into(gathered, tp_size, batch_size, out_tokens, stream);
    cudaStreamSynchronize(stream);

    torch::Tensor got_cpu = out_tokens.view({batch_size}).to(torch::kCPU);
    for (int64_t r = 0; r < batch_size; ++r) {
        EXPECT_EQ(got_cpu[r].item<int32_t>(), expected[r].item<int32_t>())
            << "mismatch at row " << r << " dtype=" << dtype;
    }
}

}  // namespace

TEST_F(DistributedArgmaxTest, PreferDistributedArgmaxDefaultsAndControlBit) {
    GptModelInputs  inputs;
    GptModelOutputs outputs;
    EXPECT_FALSE(inputs.prefer_distributed_argmax);
    EXPECT_FALSE(outputs.token_ids.defined());

    for (const bool prefer_argmax : {false, true}) {
        for (const bool target_verify : {false, true}) {
            GptModelInputs cfg;
            cfg.prefer_distributed_argmax = prefer_argmax;
            cfg.is_target_verify          = target_verify;
            const auto hints              = getModelInputShapeHints(cfg);
            const auto flags              = static_cast<uint32_t>(hints[GptModelInputIndex::modelControlFlags]);
            EXPECT_EQ((flags & GptModelInputControlFlag::kControlPreferDistributedArgmax) != 0, prefer_argmax);
            EXPECT_EQ((flags & GptModelInputControlFlag::kControlTargetVerify) != 0, target_verify);
        }
    }
}

TEST_F(DistributedArgmaxTest, GraphParamsDistributedArgmaxHooksDefaultEmpty) {
    GraphParams params;
    EXPECT_FALSE(static_cast<bool>(params.post_forward_logits_fn));
    EXPECT_FALSE(static_cast<bool>(params.post_forward_token_ids_fn));
}

#if USING_CUDA
TEST_F(DistributedArgmaxTest, ExecOpsNvlinkArgmaxHookFallbackOnCpu) {
    setNvlinkArgmaxGatherFn(0);

    auto local_cpu    = torch::zeros({2, 4}, torch::kInt32);
    auto gathered_cpu = torch::zeros({8, 4}, torch::kInt32);
    EXPECT_FALSE(tryNvlinkArgmaxAllGather(local_cpu, gathered_cpu, 4, nullptr));

    setNvlinkArgmaxGatherFn(reinterpret_cast<uintptr_t>(&dummyNvlinkArgmaxGather));
    // Must reject CPU tensors cleanly before attempting to call the device gather fn.
    EXPECT_FALSE(tryNvlinkArgmaxAllGather(local_cpu, gathered_cpu, 4, nullptr));

    setNvlinkArgmaxGatherFn(0);
}
#endif

TEST_F(DistributedArgmaxTest, PackedArgmaxBitEncodingAndTieBreakingCpuContract) {
    const int64_t              tp_size            = 4;
    const int64_t              batch_size         = 4;
    const int64_t              padded_local_vocab = 16;
    const std::vector<int64_t> vocab_limits       = {16, 16, 12, 0};
    const std::vector<int64_t> vocab_offsets      = {0, 16, 32, 44};
    const int64_t              total_valid        = 44;

    auto full_logits = torch::full({batch_size, total_valid}, -10.0f, torch::kFloat32);
    // Row 0: negative logits across valid range; maximum is -2.0 at index 41 (inside shard 2).
    full_logits[0].fill_(-12.5f);
    full_logits[0][41] = -2.0f;
    // Row 1: exact cross-shard tie between shard 0 global idx 3 and shard 2 global idx 35 -> idx 3 wins.
    full_logits[1].fill_(-1.0f);
    full_logits[1][3]  = 5.5f;
    full_logits[1][35] = 5.5f;
    // Row 2: positive winner in shard 1.
    full_logits[2][21] = 19.25f;
    // Row 3: boundary last valid token in shard 2.
    full_logits[3][43] = 8.75f;

    std::vector<int64_t> d2t_map(total_valid);
    for (int64_t i = 0; i < total_valid; ++i) {
        d2t_map[i] = 10000 + i * 3;
    }

    auto gathered = torch::empty({tp_size, 2, batch_size}, torch::kInt32);
    for (int64_t r = 0; r < tp_size; ++r) {
        auto shard = torch::full({batch_size, padded_local_vocab}, 9999.0f, torch::kFloat32);
        if (vocab_limits[r] > 0) {
            shard.narrow(1, 0, vocab_limits[r]).copy_(full_logits.narrow(1, vocab_offsets[r], vocab_limits[r]));
        }
        auto shard_acc = shard.accessor<float, 2>();
        for (int64_t b = 0; b < batch_size; ++b) {
            if (vocab_limits[r] <= 0) {
                gathered[r][0][b] = static_cast<int32_t>(0xff800000u);  // -inf
                gathered[r][1][b] = std::numeric_limits<int32_t>::max();
            } else {
                float   best_v = -std::numeric_limits<float>::infinity();
                int32_t best_i = std::numeric_limits<int32_t>::max();
                for (int64_t c = 0; c < vocab_limits[r]; ++c) {
                    const float   val = shard_acc[b][c];
                    const int32_t idx = static_cast<int32_t>(c);
                    if (isBetterCandidateHost(val, idx, best_v, best_i)) {
                        best_v = val;
                        best_i = idx;
                    }
                }
                gathered[r][0][b] = floatAsInt32Bits(best_v);
                gathered[r][1][b] = best_i + static_cast<int32_t>(vocab_offsets[r]);
            }
        }
    }

    auto expected_dense = full_logits.argmax(/*dim=*/1).to(torch::kInt32);
    for (int64_t b = 0; b < batch_size; ++b) {
        float   final_v = -std::numeric_limits<float>::infinity();
        int32_t final_i = std::numeric_limits<int32_t>::max();
        for (int64_t r = 0; r < tp_size; ++r) {
            const float   cand_v = int32BitsAsFloat(gathered[r][0][b].item<int32_t>());
            const int32_t cand_i = gathered[r][1][b].item<int32_t>();
            if (isBetterCandidateHost(cand_v, cand_i, final_v, final_i)) {
                final_v = cand_v;
                final_i = cand_i;
            }
        }
        EXPECT_EQ(final_i, expected_dense[b].item<int32_t>()) << "row=" << b;
        EXPECT_EQ(static_cast<int32_t>(d2t_map[final_i]), 10000 + expected_dense[b].item<int32_t>() * 3)
            << "d2t row=" << b;
    }
}

TEST_F(DistributedArgmaxCudaTest, Stage1AndStage2ParityAcrossDtypesAndEmptyShard) {
    const int64_t tp_size            = 4;
    const int64_t padded_local_vocab = 62144;
    // Simulate vocab_size = 186300 so shard 3 is completely beyond vocab_size (empty limit = 0)
    // and shard 2 has unaligned vocab_limit = 62012 < padded_local_vocab = 62144.
    const std::vector<int64_t> limits  = {62144, 62144, 62012, 0};
    const std::vector<int64_t> offsets = {0, 62144, 124288, 186300};

    for (auto dtype : {torch::kBFloat16, torch::kHalf, torch::kFloat32}) {
        runDistributedArgmaxCase(dtype, tp_size, /*batch_size=*/8, padded_local_vocab, limits, offsets);
    }
}

TEST_F(DistributedArgmaxCudaTest, Stage2AppliesD2tMapAndCudaGraphReplay) {
    cudaStream_t capture_stream;
    ASSERT_EQ(cudaStreamCreate(&capture_stream), cudaSuccess);

    const int64_t tp_size            = 2;
    const int64_t batch_size         = 4;
    const int64_t padded_local_vocab = 1024;
    const auto    opts_f             = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    const auto    opts_i             = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    torch::Tensor shard0   = torch::zeros({batch_size, padded_local_vocab}, opts_f);
    torch::Tensor shard1   = torch::zeros({batch_size, padded_local_vocab}, opts_f);
    torch::Tensor gathered = torch::empty({tp_size * 2, batch_size}, opts_i);
    torch::Tensor ws       = torch::empty({2, batch_size, 64}, opts_i);
    torch::Tensor out_tok  = torch::empty({batch_size, 1}, opts_i);

    std::vector<int64_t> d2t_host(2048);
    for (size_t i = 0; i < d2t_host.size(); ++i) {
        d2t_host[i] = static_cast<int64_t>(10000 + i * 3);
    }
    torch::Tensor d2t_gpu = torch::from_blob(d2t_host.data(), {2048}, torch::kInt64).clone().to(torch::kCUDA);

    auto run_graph_body = [&]() {
        torch::Tensor local0 = gathered.narrow(0, 0, 2);
        torch::Tensor local1 = gathered.narrow(0, 2, 2);
        invokeFastArgmaxWithValInto(shard0, 1000, 0, local0, ws, capture_stream);
        invokeFastArgmaxWithValInto(shard1, 1000, 1000, local1, ws, capture_stream);
        invokeReducePackedArgmaxInt32Into(
            gathered, tp_size, batch_size, out_tok, capture_stream, d2t_gpu.data_ptr<int64_t>(), d2t_gpu.numel());
    };

    // Warmup before CUDA Graph capture
    run_graph_body();
    ASSERT_EQ(cudaStreamSynchronize(capture_stream), cudaSuccess);

    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeGlobal), cudaSuccess);
    run_graph_body();
    ASSERT_EQ(cudaStreamEndCapture(capture_stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);

    for (int iter = 0; iter < 50; ++iter) {
        shard0.zero_();
        shard1.zero_();
        // Inject a tail trap after vocab_limit=1000 on both shards to ensure graph respects limit=1000.
        shard0.narrow(1, 1000, 24).fill_(50.0f);
        shard1.narrow(1, 1000, 24).fill_(50.0f);

        std::vector<int64_t> expected_draft(batch_size);
        for (int64_t r = 0; r < batch_size; ++r) {
            const int64_t g_idx = (r * 311 + iter * 17) % 2000;
            if (g_idx < 1000) {
                shard0[r][g_idx] = 8.0f + static_cast<float>(iter % 5);
            } else {
                shard1[r][g_idx - 1000] = 8.0f + static_cast<float>(iter % 5);
            }
            expected_draft[r] = g_idx;
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, capture_stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(capture_stream), cudaSuccess);

        torch::Tensor got = out_tok.view({batch_size}).to(torch::kCPU);
        for (int64_t r = 0; r < batch_size; ++r) {
            EXPECT_EQ(got[r].item<int32_t>(), static_cast<int32_t>(d2t_host[expected_draft[r]]))
                << "iter=" << iter << " row=" << r;
        }
    }

    ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(capture_stream), cudaSuccess);
}

}  // namespace rtp_llm
