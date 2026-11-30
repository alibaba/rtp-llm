#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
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

PYBIND11_EMBEDDED_MODULE(_mtp_merged_while_test_ops, m) {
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

class MtpMergedAndWhileGraphTest: public DeviceTestBase {
protected:
    static void SetUpTestSuite() {
        interpreter_ = std::make_unique<py::scoped_interpreter>();
        py::exec(R"(
import os, sys, types
sys.path = [p for p in sys.path if not os.path.isdir(os.path.join(p, "nvidia"))]
sys.modules['_hashlib'] = None
import torch
import _mtp_merged_while_test_ops as _ops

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
    def __init__(self, sequence_lengths, attn_inputs):
        self.sequence_lengths = sequence_lengths
        self.prefix_lengths_device = attn_inputs.prefix_lengths_device
        self.cu_seqlens = attn_inputs.cu_seqlens_device
        self.cu_kv_seqlens = attn_inputs.cu_kv_seqlens_device

class _MultiTokenFmhaImpl:
    requires_host_mirrors = False
    need_rope_kv_cache = True
    write_cache_store_impl = None

    def __init__(self, attn_inputs, is_cuda_graph, is_prefill):
        self.is_cuda_graph = is_cuda_graph
        self.is_prefill = is_prefill
        seq_src = attn_inputs.prefix_lengths_device if is_prefill else attn_inputs.sequence_lengths_plus_1_device
        n = int(seq_src.numel())
        cg_seq = seq_src.clone() if is_cuda_graph else seq_src
        self._cg = _MockCgParams(cg_seq, n)
        self._rope_seq_lens_buf = torch.clamp(seq_src - (0 if is_prefill else 1), min=0)
        self.rope_params = _MockRopeParams(self._rope_seq_lens_buf, attn_inputs)
        self.fmha_params = types.SimpleNamespace(block_tables=attn_inputs.kv_cache_kernel_block_id_device)

    def prepare_cuda_graph(self, attn_inputs):
        seq_src = attn_inputs.prefix_lengths_device if self.is_prefill else attn_inputs.sequence_lengths_plus_1_device
        self._cg.seq_lens.copy_(seq_src)
        self._rope_seq_lens_buf.copy_(torch.clamp(seq_src - (0 if self.is_prefill else 1), min=0))

class _DeviceOnlyFmhaImpl(_MultiTokenFmhaImpl):
    def _get_fusable_rope_seq_lens_buffer(self):
        return self._rope_seq_lens_buf

class DeterministicTargetDummyModel:
    def __init__(self, hidden_size, lm_head_weight, target_vocab_size):
        self.hidden_size = hidden_size
        # Linear pinv-like embedding directions to steer argmax cleanly in unit tests:
        # for token id `t`, produce hidden such that `lm_head @ hidden` peaks strongly at target `(t + 1) % 7` or fixed pattern.
        self.lm_head = lm_head_weight  # [V_padded, H]
        self.target_vocab_size = target_vocab_size
        # Build unit-norm rows from lm_head[:target_vocab_size] to control verify argmax deterministically.
        rows = lm_head_weight[:target_vocab_size].float()
        norms = rows.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        self.dir_bank = (rows / norms).to(lm_head_weight.dtype)

    def clone_for_cuda_graph(self):
        return self

    def cuda_graph_draft_prefill_uses_request_lanes(self):
        return True

    def initialize(self, init_resources):
        return True

    def prepare_fmha_impl(self, inputs, is_cuda_graph=False):
        return _MultiTokenFmhaImpl(inputs.attention_inputs, is_cuda_graph, inputs.attention_inputs.is_prefill)

    def forward(self, inputs, fmha_impl=None):
        token_ids = inputs.input_ids
        rows = token_ids.numel()
        # Deterministic target mapping: if token_ids[i] < 16 -> predict token_ids[i] + 1;
        # otherwise predict `(token_ids[i] % 16)` (forces predictable rejection after boundary).
        target_next = torch.where(
            token_ids < 12,
            (token_ids + 1) % self.target_vocab_size,
            torch.where(token_ids == 12, torch.full_like(token_ids, 20), (token_ids * 3 + 5) % self.target_vocab_size),
        )
        out = self.dir_bank.index_select(0, target_next.long().clamp(0, self.target_vocab_size - 1)).float() * 4.0
        col_ramp = (torch.arange(self.hidden_size, device=token_ids.device, dtype=torch.float32) * 0.01).unsqueeze(0)
        if fmha_impl is not None and hasattr(fmha_impl, "_cg"):
            n_seq = fmha_impl._cg.seq_lens.numel()
            if n_seq > 0 and rows >= n_seq:
                sp_per_tok = (fmha_impl._cg.seq_lens.repeat_interleave(max(1, rows // n_seq))[:rows].float() * 1e-4).unsqueeze(1)
                out = out + sp_per_tok + col_ramp * 0.0
        return _ops.PyModelOutputs(out.to(torch.bfloat16))

class ConfidenceDraftDummyModel:
    def __init__(self, hidden_size, target_vocab_size, spike_steps=2):
        self.hidden_size = hidden_size
        self.target_vocab_size = target_vocab_size
        self.spike_steps = spike_steps

    def clone_for_cuda_graph(self):
        return self

    def cuda_graph_draft_prefill_uses_request_lanes(self):
        return True

    def initialize(self, init_resources):
        return True

    def prepare_fmha_impl(self, inputs, is_cuda_graph=False):
        ai = inputs.attention_inputs
        if ai.is_prefill or getattr(ai, "is_target_verify", False) or getattr(ai, "is_draft_extend", False):
            return _MultiTokenFmhaImpl(ai, is_cuda_graph, ai.is_prefill)
        return _DeviceOnlyFmhaImpl(ai, is_cuda_graph, ai.is_prefill)

    def forward(self, inputs, fmha_impl=None):
        token_ids = inputs.input_ids
        rows = token_ids.numel()
        col_ramp = (
            torch.arange(self.hidden_size, device=token_ids.device, dtype=torch.float32) * 0.13 + 0.25
        ).unsqueeze(0).expand(rows, self.hidden_size)
        tok_f = token_ids.to(torch.float32).unsqueeze(1)
        out = torch.sin(col_ramp + tok_f * 0.47) * 0.25
        if inputs.input_hiddens is not None and inputs.input_hiddens.numel() > 0:
            h = inputs.input_hiddens[:rows].float()
            out = out + 0.35 * h
        if fmha_impl is not None and hasattr(fmha_impl, "_cg"):
            n_seq = fmha_impl._cg.seq_lens.numel()
            if n_seq > 0 and rows >= n_seq:
                rep = max(1, rows // n_seq)
                seq_v = fmha_impl._cg.seq_lens.repeat_interleave(rep)[:rows].float().unsqueeze(1)
                # Scale hidden amplitude when step advances past initial seq:
                # high amplitude on early steps -> peaked logits; attenuated on later steps -> flat logits.
                high_conf = (seq_v < float(4 + self.spike_steps)).to(torch.float32)
                amp = high_conf * 8.0 + (1.0 - high_conf) * 0.05
                out = out * amp + 0.02 * torch.cos(col_ramp + seq_v * 0.19)
        return _ops.PyModelOutputs(out.to(torch.bfloat16))
)");
    }

    static void TearDownTestSuite() {
        interpreter_.reset();
    }

    static CacheConfig makeTestCacheConfig(int tokens_per_block = 32,
                                         int test_block_num   = 128,
                                         int max_seq_len      = 64,
                                         int propose_step     = 8) {
        ModelConfig cache_model_config;
        cache_model_config.num_layers                          = 1;
        cache_model_config.max_seq_len                         = max_seq_len;
        cache_model_config.data_type                           = TYPE_INT8;
        cache_model_config.attn_config.kv_head_num             = 4;
        cache_model_config.attn_config.size_per_head           = 64;
        cache_model_config.attn_config.tokens_per_block        = tokens_per_block;
        cache_model_config.attn_config.kernel_tokens_per_block = tokens_per_block;
        cache_model_config.attn_config.kv_cache_dtype          = KvCacheDataType::BASE;
        setDefaultMhaKVCacheSpecDescs(cache_model_config);

        KVCacheConfig kv_cfg;
        kv_cfg.test_block_num            = test_block_num;
        kv_cfg.seq_size_per_block        = tokens_per_block;
        kv_cfg.kernel_seq_size_per_block = tokens_per_block;

        SpeculativeExecutionConfig sp_cfg;
        sp_cfg.type              = SP_TYPE_MTP;
        sp_cfg.gen_num_per_cycle = static_cast<int>(propose_step);

        ParallelismConfig p_cfg;
        auto              cache_cfg = CacheConfigCreator::createConfig(
            cache_model_config, p_cfg, kv_cfg, sp_cfg, &cache_model_config, /*is_mtp=*/true, /*is_eagle=*/false);
        const uint32_t blocks = CacheConfigCreator::computeLocalBlockNum(
            cache_cfg, cache_model_config, RuntimeConfig{}, kv_cfg, p_cfg, std::nullopt, sp_cfg);
        cache_cfg.finalizeBlockNums(blocks, RuntimeConfig{});
        return cache_cfg;
    }

    static std::shared_ptr<KVCacheManager> makeTestCacheConfigAndManager(size_t max_seq_len, size_t propose_step) {
        auto cfg = makeTestCacheConfig(
            /*tokens_per_block=*/32, /*test_block_num=*/128, static_cast<int>(max_seq_len), static_cast<int>(propose_step));
        auto mgr = std::make_shared<KVCacheManager>(cfg);
        RTP_LLM_CHECK_WITH_INFO(mgr->init(), "KVCacheManager init failed");
        return mgr;
    }

    inline static std::unique_ptr<py::scoped_interpreter> interpreter_;
};

TEST_F(MtpMergedAndWhileGraphTest, F6AMergedVerifyGreedyAndDraftPrefillParityAndLatency) {
    ensureRuntimeInitOnce();
    const auto cuda_i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64  = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    const auto cuda_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);

    constexpr int kHidden        = 64;
    constexpr int kTargetVocab   = 48;
    constexpr int kTargetPadded  = 64;  // Tests padded tail vocab zero-copy argmax!
    constexpr int kDraftVocab    = 32;
    constexpr int kPropose       = 4;

    torch::manual_seed(5051);
    auto target_head_f32 = torch::randn({kTargetPadded, kHidden}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    auto target_valid    = torch::nn::functional::normalize(
        target_head_f32.narrow(0, 0, kTargetVocab), torch::nn::functional::NormalizeFuncOptions().dim(1));
    auto target_pad      = torch::nn::functional::normalize(
        target_head_f32.narrow(0, kTargetVocab, kTargetPadded - kTargetVocab),
        torch::nn::functional::NormalizeFuncOptions().dim(1)) * 0.1f;
    auto target_lm_head = torch::cat({target_valid, target_pad}, 0).to(torch::kBFloat16).contiguous();
    auto draft_lm_head  = torch::randn({kDraftVocab, kHidden}, cuda_bf16) * 0.5f;
    auto d2t_map        = torch::arange(0, kDraftVocab, cuda_i64).contiguous();

    auto build_executor = [&](bool enable_merged_graph) {
        CustomConfig   custom;
        ModelConfig    model_config;
        RuntimeConfig  runtime_config;
        KVCacheConfig  kv_cfg;
        custom.tokens_per_block = 32;
        auto params             = createEngineInitParams(custom, model_config, runtime_config, kv_cfg);
        params.model_config_.data_type                         = DataType::TYPE_BF16;
        params.model_config_.vocab_size                        = kTargetVocab;
        params.model_config_.hidden_size                       = kHidden;
        params.model_config_.num_layers                        = 1;
        params.model_config_.max_seq_len                       = 64;
        params.model_config_.attn_config.head_num              = 4;
        params.model_config_.attn_config.kv_head_num           = 4;
        params.model_config_.attn_config.size_per_head         = 64;
        params.model_config_.attn_config.tokens_per_block      = 32;
        params.model_config_.attn_config.kernel_tokens_per_block = 32;
        params.model_config_.attn_config.rope_config.style     = RopeStyle::Base;
        setDefaultMhaKVCacheSpecDescs(params.model_config_);
        model_config                                           = params.model_config_;
        params.sp_config.type                             = SP_TYPE_MTP;
        params.sp_config.gen_num_per_cycle                = kPropose;
        params.sp_config.enable_merged_verify_draft_graph = enable_merged_graph;
        params.hw_kernel_config.enable_cuda_graph         = true;
        params.hw_kernel_config.decode_capture_batch_sizes     = {1, 2, 4};
        params.hw_kernel_config.decode_capture_seq_len_buckets = {32, 64};
        params.concurrency_config.concurrency_limit            = 4;
        params.runtime_config.max_generate_batch_size          = 4;

        params.gpt_weights.layers.resize(1);
        auto target_head     = std::make_shared<DenseWeights>();
        target_head->kernel  = target_lm_head;
        params.gpt_weights.lm_head = std::move(target_head);

        auto cache_mgr = makeTestCacheConfigAndManager(/*max_seq_len=*/64, kPropose);

        auto mtp_model_params   = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
        auto mtp_params         = std::make_unique<EngineInitParams>(params);
        mtp_params->model_id    = 1;
        mtp_params->model_config_.vocab_size       = kDraftVocab;
        mtp_params->model_config_.input_vocab_size = kTargetVocab;
        mtp_params->gpt_weights.layers.resize(1);
        auto d_head                                = std::make_shared<DenseWeights>();
        d_head->kernel                             = draft_lm_head;
        mtp_params->gpt_weights.lm_head            = std::move(d_head);
        mtp_params->gpt_weights.d2t_map            = d2t_map;
        mtp_model_params->push_back(std::move(mtp_params));

        {
            py::gil_scoped_acquire gil;
            auto main_mod     = py::module_::import("__main__");
            params.py_model   = main_mod.attr("DeterministicTargetDummyModel")(kHidden, target_lm_head, kTargetVocab);
            params.py_sp_model = main_mod.attr("ConfidenceDraftDummyModel")(kHidden, kTargetVocab, /*spike_steps=*/8);
        }

        auto propose_params = std::make_unique<ProposeModelEngineInitParams>(
            SP_TYPE_MTP, kPropose, std::move(mtp_model_params));
        auto exec = std::make_unique<MtpExecutor>(
            params, propose_params, cache_mgr, /*kv_cache_group_num=*/1, /*warm_up=*/false);
        return std::tuple{std::move(exec), model_config, runtime_config, cache_mgr};
    };

    auto [merged_exec, mc_m, rc_m, mgr_m] = build_executor(/*enable_merged_graph=*/true);
    auto [ref_exec, mc_r, rc_r, mgr_r]    = build_executor(/*enable_merged_graph=*/false);

    ASSERT_TRUE(merged_exec->model_->supportsDirectTargetVerifyReplay(/*bs=*/1, kPropose + 1));
    auto* merged_draft_prefill =
        merged_exec->sp_prefill_draft_model_ ? merged_exec->sp_prefill_draft_model_.get() : merged_exec->draft_model_.get();
    ASSERT_TRUE(merged_draft_prefill->supportsDirectDraftPrefillReplay(/*bs=*/1, kPropose + 1));

    // Verify exact parity across varied acceptance lengths (full reject: accept_len=1, partial accept: 2/3, full accept: 5)
    // and multi-batch execution (bs=1 and bs=2).
    // Note: DeterministicTargetDummyModel predicts (t + 1) when t < 12, else 20 or broken.
    // Crafting draft_tokens matching 0, 1, 2, 3, or 4 target predictions verifies every accept_len in [1..K+1]!
    auto run_verify_case = [&](MtpExecutor&               exec,
                               const ModelConfig&         mc,
                               const RuntimeConfig&       rc,
                               const std::shared_ptr<KVCacheManager>& mgr,
                               const std::vector<std::vector<int32_t>>& draft_rows,
                               bool                       force_accept) {
        ResourceContext res_ctx;
        res_ctx.cache_manager = mgr;
        res_ctx.role_type     = RoleType::PDFUSION;

        const size_t bs = draft_rows.size();
        std::list<GenerateStreamPtr> streams;
        for (size_t b = 0; b < bs; ++b) {
            auto gi                             = std::make_shared<GenerateInput>();
            gi->request_id                      = 7000 + static_cast<int64_t>(b);
            gi->input_ids                       = torch::tensor({0, 1, 2, 3}, torch::kInt32);
            gi->generate_config                 = std::make_shared<GenerateConfig>();
            gi->generate_config->do_sample      = false;
            gi->generate_config->top_k          = 1;
            gi->generate_config->force_sp_accept = force_accept;
            gi->generate_config->max_new_tokens = 32;
            auto st = std::make_shared<NormalGenerateStream>(gi, mc, rc, res_ctx, nullptr);
            st->setReserveStep(kPropose);
            RTP_LLM_CHECK_WITH_INFO(st->initKVBlock().ok(), "initKVBlock failed");
            st->reportEvent(StreamEvents::CanRun);
            RTP_LLM_CHECK_WITH_INFO(st->moveToNext() == StreamState::RUNNING, "stream failed to move to RUNNING");
            auto sp_buf    = std::make_shared<SpeculativeExecutorStreamOutput>();
            sp_buf->tokens = torch::tensor({{draft_rows[b][0]}}, torch::kInt32);
            sp_buf->hidden_states = torch::zeros({1, kHidden}, cuda_bf16);
            st->setSPOutputBuffer(sp_buf);
            st->setIsContextStream(false);
            streams.push_back(st);
        }
        StreamGroups sg(streams);

        GptModelInputs in;
        std::vector<int32_t> flat_toks;
        for (const auto& r : draft_rows) {
            flat_toks.insert(flat_toks.end(), r.begin(), r.end());
        }
        const int64_t total_toks    = static_cast<int64_t>(bs) * (kPropose + 1);
        in.combo_tokens             = torch::tensor(flat_toks, cuda_i32);
        in.combo_position_ids       = torch::arange(0, kPropose + 1, cuda_i32).unsqueeze(0).expand({static_cast<int64_t>(bs), kPropose + 1}).reshape({total_toks}).contiguous() + 4;
        in.input_lengths            = torch::full({static_cast<int64_t>(bs)}, kPropose + 1, torch::kInt32);
        in.prefix_lengths           = torch::full({static_cast<int64_t>(bs)}, 4, torch::kInt32);
        in.sequence_lengths         = torch::empty({0}, torch::kInt32);
        in.lm_output_indexes        = torch::arange(0, total_toks, torch::kInt32);
        in.kv_cache_kernel_block_id = torch::zeros({1, static_cast<int64_t>(bs), 2}, cuda_i32);
        for (size_t b = 0; b < bs; ++b) {
            in.kv_cache_kernel_block_id[0][b][0] = static_cast<int32_t>(b + 1);
            in.kv_cache_kernel_block_id[0][b][1] = static_cast<int32_t>(b + 5);
        }
        in.kv_cache_block_id        = in.kv_cache_kernel_block_id;
        in.kv_cache_group_tags      = {"full"};

        torch::Tensor draft_ids_t = torch::tensor(flat_toks, cuda_i32).reshape({static_cast<int64_t>(bs), kPropose + 1});
        SamplerOutput draft_sampler_out;
        draft_sampler_out.token_ids                = draft_ids_t.slice(1, 1);
        draft_sampler_out.token_ids_are_point_mass = true;
        auto                                  params = exec.gatherSpeculativeSamplingParamsPinned(streams);
        speculative::SpeculativeSamplerOutput spec_out;
        GptModelOutputs                       draft_prefill_out;
        SamplerOutput                         draft_prefill_sampler_out;
        torch::Tensor                         hid_dt;
        torch::Event                          accept_ev = cuda_graph::makeGraphEvent();
        int64_t                               fwd_us    = 0;
        absl::Status                          st_status;

        bool used_merged = exec.tryExecuteMergedVerifyAndDraftPrefillGraph(streams,
                                                                           sg,
                                                                           in,
                                                                           draft_sampler_out,
                                                                           draft_ids_t,
                                                                           bs,
                                                                           kPropose,
                                                                           /*spec_logits=*/false,
                                                                           /*prev_synced=*/true,
                                                                           spec_out,
                                                                           draft_prefill_out,
                                                                           draft_prefill_sampler_out,
                                                                           hid_dt,
                                                                           accept_ev,
                                                                           fwd_us,
                                                                           st_status);
        if (!used_merged) {
            auto verify_out = exec.runTargetVerifyForward(in, sg);
            auto narrowed = verify_out.logits.narrow(1, 0, kTargetVocab).contiguous();
            auto target_toks = invokeFastArgmaxInt32(narrowed, at::cuda::getCurrentCUDAStream().stream());
            spec_out = exec.speculative_sampler_->forwardGreedyDirect(params, draft_sampler_out.token_ids, target_toks, kPropose);
            exec.batch_stream_processor_->updateDecodePostDraftModelInput(
                in, verify_out, spec_out, bs, hid_dt, exec.buffer_holder_, kPropose);
            exec.broadcastPostRejectionInputs(in);
            draft_prefill_out = exec.runDraftPrefillForward(in);
            auto topk_out     = exec.fast_topk_sampler_->forward(draft_prefill_out.logits);
            draft_prefill_sampler_out.token_ids = topk_out.token_ids;
        } else {
            EXPECT_TRUE(st_status.ok());
        }
        torch::cuda::synchronize();
        return std::tuple{
            used_merged, spec_out.accept_tokens.clone(), spec_out.accept_len.clone(), draft_prefill_sampler_out.token_ids.clone()};
    };

    // Sweep accept counts: 1 (0 accepted drafts), 2, 3, 4, 5 (all 4 accepted), plus force_accept=true.
    struct VerifyCase {
        std::vector<std::vector<int32_t>> rows;
        bool                              force_accept;
        std::vector<int32_t>              expected_accept_lens;
    };
    const std::vector<VerifyCase> cases = {
        {{{1, 9, 9, 9, 9}}, false, {1}},      // target[0]=2 != draft[0]=9 -> accept_len=1
        {{{1, 2, 9, 9, 9}}, false, {2}},      // match c0(2), reject c1(3!=9) -> accept_len=2
        {{{1, 2, 3, 9, 9}}, false, {3}},      // match 2 drafts -> accept_len=3
        {{{1, 2, 3, 4, 9}}, false, {4}},      // match 3 drafts -> accept_len=4
        {{{1, 2, 3, 4, 5}}, false, {5}},      // match all 4 drafts -> accept_len=5 (all K+1!)
        {{{1, 2, 9, 9, 9}, {1, 2, 3, 4, 5}}, false, {2, 5}},  // bs=2 mixed partial & full accept
        {{{1, 9, 9, 9, 9}}, true, {5}},       // force_accept overrides mismatch -> accept_len=5
    };

    for (size_t idx = 0; idx < cases.size(); ++idx) {
        const auto& c = cases[idx];
        auto [used_m, m_toks, m_len, m_draft_next] = run_verify_case(*merged_exec, mc_m, rc_m, mgr_m, c.rows, c.force_accept);
        auto [used_r, r_toks, r_len, r_draft_next] = run_verify_case(*ref_exec, mc_r, rc_r, mgr_r, c.rows, c.force_accept);
        EXPECT_TRUE(used_m) << "case " << idx;
        EXPECT_FALSE(used_r) << "case " << idx;

        auto m_len_cpu = m_len.cpu();
        for (size_t b = 0; b < c.expected_accept_lens.size(); ++b) {
            EXPECT_EQ(m_len_cpu.data_ptr<int32_t>()[b], c.expected_accept_lens[b]) << "case " << idx << " row " << b;
        }
        EXPECT_TRUE(torch::equal(m_len, r_len)) << "accept_len parity mismatch on case " << idx;
        EXPECT_TRUE(torch::equal(m_toks, r_toks)) << "accept_tokens parity mismatch on case " << idx;
        EXPECT_TRUE(torch::equal(m_draft_next, r_draft_next)) << "draft_prefill next token parity mismatch on case " << idx;
    }
    EXPECT_EQ(merged_exec->mergedVerifyDraftGraphCountForTest(), cases.size());

    // Measure step latency: merged single graph vs unfused two-graph baseline (bs=2, K=4).
    const std::vector<std::vector<int32_t>> bench_rows = {{1, 2, 3, 9, 9}, {1, 2, 3, 4, 5}};
    for (int w = 0; w < 5; ++w) {
        (void)run_verify_case(*merged_exec, mc_m, rc_m, mgr_m, bench_rows, false);
        (void)run_verify_case(*ref_exec, mc_r, rc_r, mgr_r, bench_rows, false);
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 30; ++it) {
        (void)run_verify_case(*ref_exec, mc_r, rc_r, mgr_r, bench_rows, false);
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 30; ++it) {
        (void)run_verify_case(*merged_exec, mc_m, rc_m, mgr_m, bench_rows, false);
    }
    auto t2 = std::chrono::steady_clock::now();
    const double unfused_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 30.0;
    const double merged_us  = std::chrono::duration<double, std::micro>(t2 - t1).count() / 30.0;
    RTP_LLM_LOG_INFO(
        "[F6-A Benchmark bs=2 K=%d] unfused_verify_accept_draft=%.1f us/step, merged_single_graph=%.1f us/step",
        kPropose,
        unfused_us,
        merged_us);
}

TEST_F(MtpMergedAndWhileGraphTest, DirectReplaySucceedsWhenMergedGraphDisabled) {
    ensureRuntimeInitOnce();
    const auto cuda_i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64  = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    const auto cuda_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);

    constexpr int kHidden      = 64;
    constexpr int kTargetVocab = 48;
    constexpr int kDraftVocab  = 32;
    constexpr int kPropose     = 4;

    torch::manual_seed(6061);
    auto target_lm_head = torch::randn({kTargetVocab, kHidden}, cuda_bf16) * 0.5f;
    auto draft_lm_head  = torch::randn({kDraftVocab, kHidden}, cuda_bf16) * 0.5f;
    auto d2t_map        = torch::arange(0, kDraftVocab, cuda_i64).contiguous();

    CustomConfig   custom;
    ModelConfig    model_config;
    RuntimeConfig  runtime_config;
    KVCacheConfig  kv_cfg;
    custom.tokens_per_block = 32;
    auto params             = createEngineInitParams(custom, model_config, runtime_config, kv_cfg);
    params.model_config_.data_type                         = DataType::TYPE_BF16;
    params.model_config_.vocab_size                        = kTargetVocab;
    params.model_config_.hidden_size                       = kHidden;
    params.model_config_.num_layers                        = 1;
    params.model_config_.max_seq_len                       = 64;
    params.model_config_.attn_config.head_num              = 4;
    params.model_config_.attn_config.kv_head_num           = 4;
    params.model_config_.attn_config.size_per_head         = 64;
    params.model_config_.attn_config.tokens_per_block      = 32;
    params.model_config_.attn_config.kernel_tokens_per_block = 32;
    params.model_config_.attn_config.rope_config.style     = RopeStyle::Base;
    setDefaultMhaKVCacheSpecDescs(params.model_config_);
    params.sp_config.type                              = SP_TYPE_MTP;
    params.sp_config.gen_num_per_cycle                 = kPropose;
    params.sp_config.enable_merged_verify_draft_graph  = false;
    params.hw_kernel_config.enable_cuda_graph          = true;
    params.hw_kernel_config.decode_capture_batch_sizes = {1, 2};
    params.hw_kernel_config.decode_capture_seq_len_buckets = {32, 64};
    params.concurrency_config.concurrency_limit        = 4;
    params.runtime_config.max_generate_batch_size      = 4;

    params.gpt_weights.layers.resize(1);
    auto target_head           = std::make_shared<DenseWeights>();
    target_head->kernel        = target_lm_head;
    params.gpt_weights.lm_head = std::move(target_head);

    auto cache_mgr = makeTestCacheConfigAndManager(/*max_seq_len=*/64, kPropose);

    auto mtp_model_params   = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
    auto mtp_params         = std::make_unique<EngineInitParams>(params);
    mtp_params->model_id    = 1;
    mtp_params->model_config_.vocab_size       = kDraftVocab;
    mtp_params->model_config_.input_vocab_size = kTargetVocab;
    mtp_params->gpt_weights.layers.resize(1);
    auto d_head                        = std::make_shared<DenseWeights>();
    d_head->kernel                     = draft_lm_head;
    mtp_params->gpt_weights.lm_head    = std::move(d_head);
    mtp_params->gpt_weights.d2t_map    = d2t_map;
    mtp_model_params->push_back(std::move(mtp_params));

    {
        py::gil_scoped_acquire gil;
        auto main_mod      = py::module_::import("__main__");
        params.py_model    = main_mod.attr("DeterministicTargetDummyModel")(kHidden, target_lm_head, kTargetVocab);
        params.py_sp_model = main_mod.attr("ConfidenceDraftDummyModel")(kHidden, kTargetVocab, /*spike_steps=*/4);
    }

    auto propose_params =
        std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_MTP, kPropose, std::move(mtp_model_params));
    auto exec = std::make_unique<MtpExecutor>(
        params, propose_params, cache_mgr, /*kv_cache_group_num=*/1, /*warm_up=*/false);

    auto* target_py = dynamic_cast<PyWrappedModel*>(exec->model_.get());
    auto* draft_py  = dynamic_cast<PyWrappedModel*>(
        exec->sp_prefill_draft_model_ ? exec->sp_prefill_draft_model_.get() : exec->draft_model_.get());
    ASSERT_NE(target_py, nullptr);
    ASSERT_NE(draft_py, nullptr);

    constexpr int bs            = 1;
    constexpr int tokens_per_bs = kPropose + 1;
    auto          bt            = torch::zeros({1, bs, 2}, cuda_i32);
    bt[0][0][0]                 = 1;
    bt[0][0][1]                 = 2;

    // 1. Direct target verify path must succeed without throwing raw_cuda_graph() when merged graph is disabled,
    //    and tryPrepareDirectTargetVerifyMerged must return false cleanly.
    GptModelInputs verify_in;
    verify_in.is_target_verify          = true;
    verify_in.is_draft_extend           = false;
    verify_in.combo_tokens              = torch::tensor({1, 2, 3, 4, 5}, cuda_i32);
    verify_in.combo_position_ids        = torch::arange(4, 4 + tokens_per_bs, cuda_i32);
    verify_in.input_lengths             = torch::full({bs}, tokens_per_bs, torch::kInt32);
    verify_in.prefix_lengths            = torch::full({bs}, 4, cuda_i32);
    verify_in.sequence_lengths          = torch::empty({0}, cuda_i32);
    verify_in.lm_output_indexes         = torch::arange(0, tokens_per_bs, torch::kInt32);
    verify_in.kv_cache_kernel_block_id  = bt;
    verify_in.kv_cache_block_id         = bt;
    verify_in.kv_cache_group_tags       = {"full"};

    mtp_device_kernels::DirectMultiTokenGraphInputsParams kernel_params;
    CudaGraphRunner::DirectMultiTokenGraphDescriptor      desc;
    at::Device                                            out_dev = torch::kCUDA;
    EXPECT_FALSE(target_py->tryPrepareDirectTargetVerifyMerged(verify_in, kernel_params, desc, out_dev));
    EXPECT_EQ(desc.raw_graph, nullptr);

    GptModelOutputs verify_out;
    EXPECT_TRUE(target_py->tryForwardDirectTargetVerify(verify_in, verify_out));
    EXPECT_TRUE(verify_out.logits.defined());
    EXPECT_EQ(verify_out.logits.size(0), tokens_per_bs);

    // 2. Direct draft prefill path must succeed without throwing raw_cuda_graph() when merged graph is disabled,
    //    and tryPrepareDirectDraftPrefillMerged must return false cleanly.
    GptModelInputs draft_in;
    draft_in.is_target_verify         = false;
    draft_in.is_draft_extend          = true;
    draft_in.combo_tokens             = torch::tensor({2, 3, 4, 5, 6}, cuda_i32);
    draft_in.combo_position_ids       = torch::arange(4, 4 + tokens_per_bs, cuda_i32);
    draft_in.input_lengths            = torch::full({bs}, tokens_per_bs, cuda_i32);
    draft_in.prefix_lengths           = torch::full({bs}, 4, cuda_i32);
    draft_in.sequence_lengths         = torch::empty({0}, cuda_i32);
    draft_in.lm_output_indexes        = torch::tensor({1}, cuda_i32);
    draft_in.last_hidden_states       = torch::randn({tokens_per_bs, kHidden}, cuda_bf16) * 0.2f;
    draft_in.kv_cache_kernel_block_id = bt;
    draft_in.kv_cache_block_id        = bt;
    draft_in.kv_cache_group_tags      = {"full"};

    desc = {};
    EXPECT_FALSE(draft_py->tryPrepareDirectDraftPrefillMerged(draft_in, tokens_per_bs, kernel_params, desc, out_dev));
    EXPECT_EQ(desc.raw_graph, nullptr);

    GptModelOutputs draft_out;
    EXPECT_TRUE(draft_py->tryForwardDirectDraftPrefill(draft_in, draft_out));
    EXPECT_TRUE(draft_out.logits.defined());
    EXPECT_EQ(draft_out.logits.size(0), bs);
}

}  // namespace
}  // namespace rtp_llm
