#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include "torch/all.h"
#include "gtest/gtest.h"

#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/TestLayoutSpec.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/test/MockEngine.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"

#define private public
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpDevicePrepareKernels.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"
#undef private

namespace py = pybind11;

namespace rtp_llm {
void registerExecCtxOps(pybind11::module& m);
}

PYBIND11_EMBEDDED_MODULE(_mtp_draft_graph_test_ops, m) {
    torch_ext::registerPyOpDefs(m);
    rtp_llm::registerExecCtxOps(m);
}

namespace rtp_llm {
namespace {

void ensureRuntimeInitOnce() {
    static std::once_flag once;
    std::call_once(once, []() {
        if (!isRuntimeInitialized()) {
            initRuntime(0);
        }
    });
}

class MtpMultiStepDraftGraphTest: public DeviceTestBase {
protected:
    static void SetUpTestSuite() {
        interpreter_ = std::make_unique<py::scoped_interpreter>();
        py::exec(R"(
import os, sys, types
sys.path = [p for p in sys.path if not os.path.isdir(os.path.join(p, "nvidia"))]
sys.modules['_hashlib'] = None
import torch
import _mtp_draft_graph_test_ops as _ops

models_py = types.ModuleType("rtp_llm.models_py")
models_py.__path__ = []
distributed = types.ModuleType("rtp_llm.models_py.distributed")
distributed.__path__ = []
collectives = types.ModuleType("rtp_llm.models_py.distributed.all_reduce")
collectives.begin_graph_capture = lambda: None
collectives.end_graph_capture = lambda: None
collectives.abort_graph_capture = lambda: None
rocm_rccl = types.ModuleType("rtp_llm.models_py.distributed.rocm_rccl")
rocm_rccl.set_graph_capture_nccl_comm = lambda *_args: None
rocm_rccl.enter_graph_capture_mode = lambda *_args: None
rocm_rccl.exit_graph_capture_mode = lambda: None
rocm_rccl.finish_hipgraph_capture_session = lambda: None
collective_torch = types.ModuleType("rtp_llm.models_py.distributed.collective_torch")
collective_torch.Group = types.SimpleNamespace(STAGE="STAGE", TP="TP")
collective_torch.barrier = lambda *_args: None

sys.modules["rtp_llm.models_py"] = models_py
sys.modules["rtp_llm.models_py.distributed"] = distributed
sys.modules["rtp_llm.models_py.distributed.all_reduce"] = collectives
sys.modules["rtp_llm.models_py.distributed.rocm_rccl"] = rocm_rccl
sys.modules["rtp_llm.models_py.distributed.collective_torch"] = collective_torch

class _MockCgParams:
    def __init__(self, seq_lens, n):
        self.seq_lens = seq_lens
        self.kv_cache_offset = None
        self.N = n

class _MockRopeParams:
    def __init__(self, sequence_lengths):
        self.sequence_lengths = sequence_lengths

class _FusableDraftFmhaImpl:
    requires_host_mirrors = False
    need_rope_kv_cache = True
    write_cache_store_impl = None

    def __init__(self, seq_lens_plus_1, block_tables, is_cuda_graph):
        self.is_cuda_graph = is_cuda_graph
        n = int(seq_lens_plus_1.numel())
        cg_seq = seq_lens_plus_1.clone() if is_cuda_graph else seq_lens_plus_1
        self._cg = _MockCgParams(cg_seq, n)
        self._rope_seq_lens_buf = torch.clamp(seq_lens_plus_1 - 1, min=0)
        self.rope_params = _MockRopeParams(self._rope_seq_lens_buf)
        self.fmha_params = types.SimpleNamespace(block_tables=block_tables)
        self.prepare_calls = 0

    def _get_fusable_rope_seq_lens_buffer(self):
        return self._rope_seq_lens_buf

    def prepare_cuda_graph(self, attn_inputs):
        self.prepare_calls += 1
        src = attn_inputs.sequence_lengths_plus_1_device
        self._cg.seq_lens.copy_(src)
        self._rope_seq_lens_buf.copy_(torch.clamp(src - 1, min=0))

class _PrefillStubFmhaImpl:
    requires_host_mirrors = True

    def prepare_cuda_graph(self, attn_inputs):
        pass

class StatefulDraftDummyModel:
    def __init__(self, hidden_size, position_id_len_factor=0):
        self.hidden_size = hidden_size
        self.position_id_len_factor = position_id_len_factor
        self.forward_calls = 0

    def clone_for_cuda_graph(self):
        return self

    def cuda_graph_draft_prefill_uses_request_lanes(self):
        return True

    def initialize(self, init_resources):
        return True

    def prepare_fmha_impl(self, inputs, is_cuda_graph=False):
        if inputs.attention_inputs.is_prefill:
            return _PrefillStubFmhaImpl()
        return _FusableDraftFmhaImpl(
            inputs.attention_inputs.sequence_lengths_plus_1_device,
            inputs.attention_inputs.kv_cache_kernel_block_id_device,
            is_cuda_graph,
        )

    def forward(self, inputs, fmha_impl=None):
        self.forward_calls += 1
        token_ids = inputs.input_ids
        rows = token_ids.numel()
        col_ramp = (
            torch.arange(self.hidden_size, device=token_ids.device, dtype=torch.float32) * 0.17 + 0.31
        ).unsqueeze(0).expand(rows, self.hidden_size)
        tok_f = token_ids.to(torch.float32).unsqueeze(1)
        out = torch.sin(col_ramp + tok_f * 0.73)
        if inputs.input_hiddens is not None and inputs.input_hiddens.numel() > 0:
            # Mix input hidden state nonlinearly so multi-step dependencies compound across steps.
            h = inputs.input_hiddens[:rows].float()
            rolled = torch.roll(h, shifts=1, dims=-1)
            out = out + 0.45 * h + 0.25 * torch.tanh(rolled)
        if fmha_impl is not None and hasattr(fmha_impl, "_cg"):
            seq_p1 = fmha_impl._cg.seq_lens[:rows].to(torch.float32).unsqueeze(1)
            rope_sl = fmha_impl._rope_seq_lens_buf[:rows].to(torch.float32).unsqueeze(1)
            bt_col0 = fmha_impl.fmha_params.block_tables[:rows, :1].to(torch.float32)
            out = out + 0.11 * torch.cos(col_ramp + seq_p1 * 0.41 + rope_sl * 0.29 + bt_col0 * 0.13)
        if (
            self.position_id_len_factor > 0
            and inputs.combo_position_ids is not None
            and inputs.combo_position_ids.numel() > 0
        ):
            pos = inputs.combo_position_ids[: rows * self.position_id_len_factor].view(rows, self.position_id_len_factor).float()
            out = out + 0.09 * torch.sin(col_ramp[:, :1] + pos[:, :1] * 0.53)
        return _ops.PyModelOutputs(out.to(torch.bfloat16))
)");
    }

    static void TearDownTestSuite() {
        interpreter_.reset();
    }

    struct DraftHarness {
        std::shared_ptr<KVCacheManager> cache_manager;
        std::unique_ptr<PyWrappedModel> model;
        py::object                      py_model;
    };

    static CacheConfig makeTestCacheConfig(int tokens_per_block = 32, int test_block_num = 32, int max_seq_len = 64, int propose_step = 12) {
        ModelConfig cache_model_config;
        cache_model_config.num_layers                         = 1;
        cache_model_config.max_seq_len                        = max_seq_len;
        cache_model_config.data_type                          = TYPE_INT8;
        cache_model_config.attn_config.kv_head_num            = 4;
        cache_model_config.attn_config.size_per_head          = 64;
        cache_model_config.attn_config.tokens_per_block       = tokens_per_block;
        cache_model_config.attn_config.kernel_tokens_per_block = tokens_per_block;
        cache_model_config.attn_config.kv_cache_dtype         = KvCacheDataType::BASE;
        setDefaultMhaKVCacheSpecDescs(cache_model_config);

        KVCacheConfig kv_cfg;
        kv_cfg.test_block_num            = test_block_num;
        kv_cfg.seq_size_per_block        = tokens_per_block;
        kv_cfg.kernel_seq_size_per_block = tokens_per_block;

        SpeculativeExecutionConfig sp_cfg;
        sp_cfg.type              = SP_TYPE_MTP;
        sp_cfg.gen_num_per_cycle = static_cast<int>(propose_step);

        ParallelismConfig p_cfg;
        auto cache_cfg = CacheConfigCreator::createConfig(
            cache_model_config, p_cfg, kv_cfg, sp_cfg, &cache_model_config, /*is_mtp=*/true, /*is_eagle=*/false);
        const uint32_t blocks =
            CacheConfigCreator::computeLocalBlockNum(cache_cfg, cache_model_config, RuntimeConfig{}, kv_cfg, p_cfg, std::nullopt, sp_cfg);
        cache_cfg.finalizeBlockNums(blocks, RuntimeConfig{});
        return cache_cfg;
    }

    DraftHarness buildDraftModelHarness(int                     hidden_size,
                                        int                     draft_vocab_size,
                                        int                     target_vocab_size,
                                        const torch::Tensor&    lm_head_bf16,
                                        const torch::Tensor&    d2t_map,
                                        const std::vector<int>& decode_bs_buckets,
                                        const std::vector<int>& decode_seq_buckets,
                                        int                     propose_step,
                                        int                     position_id_len_factor = 0,
                                        bool                    check_nan              = false) {
        ensureRuntimeInitOnce();

        const auto cache_cfg = makeTestCacheConfig(/*tokens_per_block=*/32, /*test_block_num=*/32, /*max_seq_len=*/64, propose_step);
        auto       manager   = std::make_shared<KVCacheManager>(cache_cfg);
        RTP_LLM_CHECK_WITH_INFO(manager->init(), "KVCacheManager init failed");
        const auto layout = manager->getMTPModuleGroupedCacheLayerLayout(0);

        Weights weights;
        weights.layers.resize(1);
        auto lm_head    = std::make_shared<DenseWeights>();
        lm_head->kernel = lm_head_bf16;
        weights.lm_head = std::move(lm_head);
        weights.d2t_map = d2t_map;

        GptModelDescription desc;
        desc.data_type                    = DataType::TYPE_BF16;
        desc.norm_type                    = NormType::rmsnorm;
        desc.attention_conf.head_num      = 4;
        desc.attention_conf.kv_head_num   = 4;
        desc.attention_conf.size_per_head = 64;
        if (position_id_len_factor > 0) {
            desc.attention_conf.rope_config.style        = RopeStyle::Mrope;
            desc.attention_conf.rope_config.index_factor = position_id_len_factor;
        } else {
            desc.attention_conf.rope_config.style = RopeStyle::Base;
        }
        (void)draft_vocab_size;
        (void)target_vocab_size;

        HWKernelConfig hw_cfg;
        hw_cfg.enable_cuda_graph              = true;
        hw_cfg.decode_capture_batch_sizes     = decode_bs_buckets;
        hw_cfg.decode_capture_seq_len_buckets = decode_seq_buckets;

        SpeculativeExecutionConfig sp_cfg;
        sp_cfg.type              = SP_TYPE_MTP;
        sp_cfg.gen_num_per_cycle = propose_step;

        ConcurrencyConfig conc_cfg;
        conc_cfg.concurrency_limit = decode_bs_buckets.empty() ? 8 : decode_bs_buckets.back();

        RuntimeConfig rt_cfg;
        rt_cfg.max_generate_batch_size = conc_cfg.concurrency_limit;

        ProfilingDebugLoggingConfig prof_cfg;
        prof_cfg.check_nan = check_nan;

        GptModelInitParams params{std::move(weights),
                                  std::move(desc),
                                  std::make_optional(layout),
                                  /*model_id=*/1,
                                  ParallelismConfig{},
                                  std::move(hw_cfg),
                                  std::move(prof_cfg),
                                  std::move(rt_cfg),
                                  std::move(conc_cfg),
                                  std::move(sp_cfg),
                                  /*max_seq_len=*/64,
                                  hidden_size,
                                  manager,
                                  /*mtp_cache_config_index=*/std::make_optional(0)};
        params.kernel_block_table_width = 2;

        py::gil_scoped_acquire gil;
        py::object             cls = py::module_::import("__main__").attr("StatefulDraftDummyModel");
        py::object             py_model = cls(hidden_size, position_id_len_factor);
        auto wrapped = std::make_unique<PyWrappedModel>(
            params, py_model, /*is_prefill_cuda_graph_mode=*/false, /*use_spec_decoding=*/false);
        return DraftHarness{std::move(manager), std::move(wrapped), std::move(py_model)};
    }

    static GptModelInputs makeDraftDecodeInputs(int                  batch_size,
                                                const torch::Tensor& tokens_cuda,
                                                const torch::Tensor& hiddens_cuda,
                                                const torch::Tensor& seq_lens_cuda,
                                                const torch::Tensor& block_table_cuda,
                                                const torch::Tensor& pos_ids_cuda = torch::Tensor()) {
        GptModelInputs inputs;
        inputs.combo_tokens             = tokens_cuda;
        inputs.input_lengths            = torch::ones({batch_size}, torch::kInt32);
        inputs.prefix_lengths           = torch::empty({0}, torch::kInt32);
        inputs.sequence_lengths         = seq_lens_cuda;
        inputs.last_hidden_states       = hiddens_cuda;
        inputs.kv_cache_kernel_block_id = block_table_cuda;
        if (pos_ids_cuda.defined()) {
            inputs.combo_position_ids = pos_ids_cuda;
        }
        return inputs;
    }

    inline static std::unique_ptr<py::scoped_interpreter> interpreter_;
};

TEST_F(MtpMultiStepDraftGraphTest, BorrowedHiddenOutputsZeroCloneParity) {
    const auto cuda_i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    constexpr int kHidden = 16;
    constexpr int kVocab  = 32;
    constexpr int kBs     = 2;

    torch::manual_seed(11);
    auto lm_head = torch::randn({kVocab, kHidden}, cuda_bf16) * 0.2f;
    auto harness = buildDraftModelHarness(
        kHidden, kVocab, kVocab, lm_head, torch::Tensor(), /*decode_bs_buckets=*/{1, 2}, /*decode_seq_buckets=*/{16}, 4);
    ASSERT_TRUE(harness.model != nullptr);

    auto tok0  = torch::tensor({3, 7}, cuda_i32);
    auto hid0  = torch::randn({kBs, kHidden}, cuda_bf16) * 0.1f;
    auto seq0  = torch::tensor({4, 6}, cuda_i32);
    auto bt    = torch::tensor({{1, 2}, {3, 4}}, cuda_i32);
    auto in0   = makeDraftDecodeInputs(kBs, tok0, hid0, seq0, bt);

    // Default behavior clones hidden states on every step.
    ASSERT_FALSE(harness.model->borrowDirectDecodeHiddenOutputs());
    auto cloned0     = harness.model->forward(in0);
    auto cloned0_ref = cloned0.all_hidden_states.clone();
    auto seq1        = torch::tensor({5, 7}, cuda_i32);
    auto tok1        = torch::tensor({9, 11}, cuda_i32);
    auto in1         = makeDraftDecodeInputs(kBs, tok1, cloned0.all_hidden_states, seq1, bt);
    auto cloned1     = harness.model->forwardDecodeContinuation(in1);
    EXPECT_NE(cloned0.all_hidden_states.data_ptr(), cloned1.all_hidden_states.data_ptr());

    // Opt-in borrowed hidden outputs eliminate .clone() across step 0 and continuation.
    harness.model->setBorrowDirectDecodeHiddenOutputs(true);
    auto borrowed0          = harness.model->forward(in0);
    auto borrowed0_ptr      = borrowed0.all_hidden_states.data_ptr();
    auto borrowed0_snapshot = borrowed0.all_hidden_states.clone();
    EXPECT_TRUE(torch::equal(borrowed0_snapshot, cloned0_ref));

    auto in1_b     = makeDraftDecodeInputs(kBs, tok1, borrowed0.all_hidden_states, seq1, bt);
    auto borrowed1 = harness.model->forwardDecodeContinuation(in1_b);
    EXPECT_EQ(borrowed1.all_hidden_states.data_ptr(), borrowed0_ptr);
    EXPECT_TRUE(torch::equal(borrowed1.all_hidden_states, cloned1.all_hidden_states));

    // Requesting need_all_hidden_states forces an owned clone even while borrow is enabled.
    auto in0_all_hid                  = in0;
    in0_all_hid.need_all_hidden_states = true;
    auto forced_clone                 = harness.model->forward(in0_all_hid);
    EXPECT_NE(forced_clone.all_hidden_states.data_ptr(), borrowed0_ptr);
    EXPECT_TRUE(torch::equal(forced_clone.all_hidden_states, cloned0_ref));
}

TEST_F(MtpMultiStepDraftGraphTest, FusedMultiStepDraftGraphBitExactAcrossK4K8K12WithD2tAndPos) {
    const auto cuda_i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64  = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    const auto cuda_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    constexpr int kHidden      = 32;
    constexpr int kDraftVocab  = 32;
    constexpr int kTargetVocab = 248320;

    torch::manual_seed(2026);
    auto lm_head = torch::randn({kDraftVocab, kHidden}, cuda_bf16) * 0.5f;
    // Sparse non-contiguous target vocabulary IDs across Qwen3.5 248K range.
    std::vector<int64_t> sparse_targets;
    sparse_targets.reserve(kDraftVocab);
    for (int i = 0; i < kDraftVocab; ++i) {
        sparse_targets.push_back((static_cast<int64_t>(i) * 7919 + 17) % kTargetVocab);
    }
    auto d2t_sparse = torch::tensor(sparse_targets, cuda_i64);

    for (const bool use_d2t : {false, true}) {
        for (const int pos_factor : {0, 1}) {
            SCOPED_TRACE(::testing::Message() << "use_d2t=" << use_d2t << ", pos_factor=" << pos_factor);
            const auto d2t_map = use_d2t ? d2t_sparse : torch::Tensor();
            auto       harness = buildDraftModelHarness(kHidden,
                                                  kDraftVocab,
                                                  use_d2t ? kTargetVocab : kDraftVocab,
                                                  lm_head,
                                                  d2t_map,
                                                  /*decode_bs_buckets=*/{1, 4, 8},
                                                  /*decode_seq_buckets=*/{32, 64},
                                                  /*propose_step=*/12,
                                                  pos_factor);

            // Capture fused graphs for K in {4, 8, 12} -> k_steps in {3, 7, 11}, using exact production sampler.
            auto d2t_copy = d2t_map;
            CudaGraphRunner::MultiStepSampleFn sample_fn =
                [d2t_copy](const at::Tensor& logits, int bs) -> at::Tensor {
                auto tok = invokeFastArgmaxInt32(
                    logits, c10::cuda::getCurrentCUDAStream(logits.device().index()).stream());
                if (d2t_copy.defined() && d2t_copy.numel() > 0) {
                    execMappingDraft2Target({tok, d2t_copy, bs, 0, 1});
                }
                return tok;
            };
            harness.model->initMultiStepDraftDecodeGraphs(std::vector<int>{3, 7, 11}, d2t_map, sample_fn);

            speculative::FastTopKSampler unfused_sampler(d2t_map, /*materialize_all_probs=*/false);

            for (const int batch_size : {1, 2, 4, 6}) {
                for (const int k_propose : {4, 8, 12}) {
                    const int k_steps = k_propose - 1;
                    ASSERT_TRUE(harness.model->supportsDirectMultiStepDraftDecode(batch_size, k_steps))
                        << "bs=" << batch_size << " k_steps=" << k_steps;

                    std::vector<int32_t> init_toks(batch_size);
                    for (int b = 0; b < batch_size; ++b) {
                        init_toks[b] = use_d2t ? static_cast<int32_t>(sparse_targets[(b * 5 + 3) % kDraftVocab]) :
                                                 ((b * 5 + 3) % kDraftVocab);
                    }
                    auto tok0 = torch::tensor(init_toks, cuda_i32);
                    auto hid0 = torch::randn({batch_size, kHidden}, cuda_bf16) * 0.15f;
                    auto seq0 = torch::arange(2, 2 + batch_size, cuda_i32);
                    auto bt   = torch::zeros({batch_size, 2}, cuda_i32);
                    for (int b = 0; b < batch_size; ++b) {
                        bt[b][0] = b + 1;
                        bt[b][1] = b + 1 + 8;
                    }
                    torch::Tensor pos0;
                    if (pos_factor > 0) {
                        pos0 = torch::arange(5, 5 + batch_size * pos_factor, cuda_i32);
                    }

                    // 1) Reference unfused step-by-step execution
                    std::vector<torch::Tensor> ref_cols;
                    auto                       step_in = makeDraftDecodeInputs(batch_size, tok0, hid0, seq0, bt, pos0);
                    step_in.allow_borrowed_graph_logits = true;
                    harness.model->setBorrowDirectDecodeHiddenOutputs(true);
                    for (int step = 0; step < k_steps; ++step) {
                        auto out = (step == 0) ? harness.model->forward(step_in) :
                                                 harness.model->forwardDecodeContinuation(step_in);
                        auto sampled = unfused_sampler.forward(out.logits, 1);
                        auto tok_col = sampled.token_ids.reshape({batch_size}).to(torch::kInt32);
                        ref_cols.push_back(tok_col.clone());
                        if (step + 1 < k_steps) {
                            auto next_seq = torch::empty_like(step_in.sequence_lengths);
                            auto next_pos =
                                step_in.combo_position_ids.defined() ? torch::empty_like(step_in.combo_position_ids) :
                                                                       torch::Tensor();
                            mtp_device_kernels::invokeMtpAdvanceDraftInput(
                                step_in.sequence_lengths, step_in.combo_position_ids, next_seq, next_pos);
                            step_in.combo_tokens       = tok_col;
                            step_in.last_hidden_states = out.all_hidden_states;
                            step_in.sequence_lengths   = next_seq;
                            if (next_pos.defined()) {
                                step_in.combo_position_ids = next_pos;
                            }
                        }
                    }
                    auto ref_tokens = torch::stack(ref_cols, 0).contiguous();  // [k_steps, batch_size]

                    // 2) Fused single multi-step CUDA graph replay
                    auto          fused_in = makeDraftDecodeInputs(batch_size, tok0, hid0, seq0, bt, pos0);
                    torch::Tensor fused_tokens;
                    ASSERT_TRUE(harness.model->tryForwardMultiStepDraftDecode(fused_in, k_steps, fused_tokens));
                    torch::cuda::synchronize();

                    ASSERT_EQ(fused_tokens.sizes(), (std::vector<int64_t>{k_steps, batch_size}));
                    EXPECT_EQ(fused_tokens.scalar_type(), torch::kInt32);
                    EXPECT_TRUE(fused_tokens.is_cuda());
                    // Verify each step row slice is stride-1 contiguous for direct column consumption.
                    for (int s = 0; s < k_steps; ++s) {
                        EXPECT_TRUE(fused_tokens[s].is_contiguous());
                    }
                    EXPECT_TRUE(torch::equal(fused_tokens, ref_tokens))
                        << "Mismatch for bs=" << batch_size << " k_propose=" << k_propose;
                }
            }
        }
    }
}

TEST_F(MtpMultiStepDraftGraphTest, MtpExecutorDynamicKScheduleDraftDecodeParityAndD2tValidation) {
    ensureRuntimeInitOnce();
    const auto cuda_i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64  = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    const auto cuda_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);

    constexpr int kHidden      = 32;
    constexpr int kDraftVocab  = 32;
    constexpr int kTargetVocab = 256;
    constexpr int kMaxPropose  = 12;

    torch::manual_seed(3031);
    auto lm_head = torch::randn({kDraftVocab, kHidden}, cuda_bf16) * 0.5f;
    auto d2t_map = torch::arange(0, kTargetVocab, kTargetVocab / kDraftVocab, cuda_i64).narrow(0, 0, kDraftVocab).contiguous();

    auto make_executor = [&](const torch::Tensor& test_d2t, bool enable_cuda_graph) -> std::tuple<std::unique_ptr<MtpExecutor>, ModelConfig, RuntimeConfig, ResourceContext> {
        CustomConfig   custom;
        ModelConfig    model_config;
        RuntimeConfig  runtime_config;
        KVCacheConfig  kv_cfg;
        custom.tokens_per_block = 32;
        auto params             = createEngineInitParams(custom, model_config, runtime_config, kv_cfg);
        model_config.data_type                         = DataType::TYPE_BF16;
        model_config.vocab_size                        = kTargetVocab;
        model_config.hidden_size                       = kHidden;
        model_config.num_layers                        = 1;
        model_config.max_seq_len                       = 64;
        model_config.attn_config.head_num              = 4;
        model_config.attn_config.kv_head_num           = 4;
        model_config.attn_config.size_per_head         = 64;
        model_config.attn_config.rope_config.style     = RopeStyle::Base;
        setDefaultMhaKVCacheSpecDescs(model_config);
        params.model_config_                           = model_config;
        params.sp_config.type                          = SP_TYPE_MTP;
        params.sp_config.gen_num_per_cycle             = kMaxPropose;
        params.sp_config.dynamic_k_schedule            = "4:12,8:8,48:4";
        params.hw_kernel_config.enable_cuda_graph      = enable_cuda_graph;
        params.hw_kernel_config.decode_capture_batch_sizes     = {1, 4, 8, 12};
        params.hw_kernel_config.decode_capture_seq_len_buckets = {32, 64};
        params.concurrency_config.concurrency_limit    = 12;
        params.runtime_config.max_generate_batch_size  = 12;

        auto cache_cfg     = makeTestCacheConfig(/*tokens_per_block=*/32, /*test_block_num=*/64, /*max_seq_len=*/64, kMaxPropose);
        auto cache_manager = std::make_shared<KVCacheManager>(cache_cfg);
        RTP_LLM_CHECK_WITH_INFO(cache_manager->init(), "KVCacheManager init failed");

        auto mtp_model_params = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
        auto mtp_params       = std::make_unique<EngineInitParams>(params);
        mtp_params->model_id  = 1;
        mtp_params->model_config_.vocab_size       = kDraftVocab;
        mtp_params->model_config_.input_vocab_size = kTargetVocab;
        auto draft_lm_head                         = std::make_shared<DenseWeights>();
        draft_lm_head->kernel                      = lm_head;
        mtp_params->gpt_weights.lm_head            = std::move(draft_lm_head);
        mtp_params->gpt_weights.d2t_map            = test_d2t;
        mtp_model_params->push_back(std::move(mtp_params));

        {
            py::gil_scoped_acquire gil;
            py::object cls     = py::module_::import("__main__").attr("StatefulDraftDummyModel");
            params.py_sp_model = cls(kHidden, /*position_id_len_factor=*/0);
        }

        auto propose_params = std::make_unique<ProposeModelEngineInitParams>(
            SP_TYPE_MTP, kMaxPropose, std::move(mtp_model_params));

        ResourceContext res_ctx;
        res_ctx.cache_manager = cache_manager;
        res_ctx.role_type     = RoleType::PDFUSION;

        auto exec = std::make_unique<MtpExecutor>(
            params, propose_params, cache_manager, /*kv_cache_group_num=*/1, /*warm_up=*/false);
        return {std::move(exec), model_config, runtime_config, res_ctx};
    };

    // Out-of-range d2t_map on reduced-vocab non-DSpARK MTP must fail fast.
    auto bad_d2t    = d2t_map.clone();
    bad_d2t[0]      = kTargetVocab + 5;
    EXPECT_THROW(make_executor(bad_d2t, /*enable_cuda_graph=*/false), std::runtime_error);

    auto [fused_exec, model_cfg, rt_cfg, res_ctx] = make_executor(d2t_map, /*enable_cuda_graph=*/true);
    auto [ref_exec, _m, _r, _res]                 = make_executor(d2t_map, /*enable_cuda_graph=*/false);

    auto* py_draft = dynamic_cast<PyWrappedModel*>(fused_exec->draft_model_.get());
    ASSERT_NE(py_draft, nullptr);
    // Verify Dynamic-K E4 tiers captured exact fused multi-step graphs.
    EXPECT_TRUE(py_draft->supportsDirectMultiStepDraftDecode(/*bs=*/2, /*k_steps=*/11));   // tier 0 (bs<=4 -> K=12)
    EXPECT_TRUE(py_draft->supportsDirectMultiStepDraftDecode(/*bs=*/6, /*k_steps=*/7));    // tier 1 (bs<=8 -> K=8)
    EXPECT_TRUE(py_draft->supportsDirectMultiStepDraftDecode(/*bs=*/10, /*k_steps=*/3));   // tier 2 (bs<=48 -> K=4)

    for (const size_t batch_size : {size_t{2}, size_t{6}, size_t{10}}) {
        const size_t eff_k = fused_exec->resolveEffectiveProposeStep(batch_size);
        std::list<GenerateStreamPtr> streams;
        for (size_t b = 0; b < batch_size; ++b) {
            auto gi              = std::make_shared<GenerateInput>();
            gi->generate_config  = std::make_shared<GenerateConfig>();
            gi->input_ids        = torch::tensor({0, 1}, torch::kInt32);
            auto st              = std::make_shared<NormalGenerateStream>(gi, model_cfg, rt_cfg, res_ctx, nullptr);
            auto sp_buf          = std::make_shared<SpeculativeExecutorStreamOutput>();
            sp_buf->tokens       = torch::tensor({{static_cast<int32_t>(d2t_map[b % kDraftVocab].item<int64_t>())}}, torch::kInt32);
            st->setSPOutputBuffer(sp_buf);
            streams.push_back(st);
        }
        StreamGroups sg(streams);

        auto seq0 = torch::full({static_cast<int64_t>(batch_size)}, 4, cuda_i32);
        auto tok0 = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
        auto hid0 = torch::randn({static_cast<int64_t>(batch_size), kHidden}, cuda_bf16) * 0.1f;
        auto bt   = torch::zeros({static_cast<int64_t>(batch_size), 2}, cuda_i32);
        for (size_t b = 0; b < batch_size; ++b) {
            tok0[b]  = static_cast<int32_t>(d2t_map[(b * 3 + 1) % kDraftVocab].item<int64_t>());
            bt[b][0] = static_cast<int32_t>(b + 1);
            bt[b][1] = static_cast<int32_t>(b + 1 + batch_size);
        }

        auto make_exec_in = [&]() {
            GptModelInputs in;
            in.combo_tokens             = tok0.clone();
            in.input_lengths            = torch::ones({static_cast<int64_t>(batch_size)}, torch::kInt32);
            in.prefix_lengths           = torch::empty({0}, torch::kInt32);
            in.sequence_lengths         = seq0.clone();
            in.last_hidden_states       = hid0.clone();
            in.kv_cache_kernel_block_id = bt.clone();
            return in;
        };

        auto                        fused_in = make_exec_in();
        std::vector<torch::Tensor>  fused_probs;
        torch::Tensor               fused_ids_t;
        int64_t                     fused_fwd_us = 0;
        fused_exec->draftModelDecode(fused_in, sg, fused_probs, fused_ids_t, fused_fwd_us, eff_k);

        auto                        ref_in = make_exec_in();
        std::vector<torch::Tensor>  ref_probs;
        torch::Tensor               ref_ids_t;
        int64_t                     ref_fwd_us = 0;
        ref_exec->draftModelDecode(ref_in, sg, ref_probs, ref_ids_t, ref_fwd_us, eff_k);

        torch::cuda::synchronize();
        ASSERT_EQ(fused_ids_t.sizes(), (std::vector<int64_t>{static_cast<int64_t>(batch_size), static_cast<int64_t>(eff_k + 1)}));
        EXPECT_TRUE(torch::equal(fused_ids_t, ref_ids_t)) << "E4 tier mismatch at bs=" << batch_size << " eff_k=" << eff_k;
    }
}

}  // namespace
}  // namespace rtp_llm
