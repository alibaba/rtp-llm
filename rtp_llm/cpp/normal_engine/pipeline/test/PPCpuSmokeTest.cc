#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <pybind11/embed.h>
#include "gtest/gtest.h"
#include "torch/all.h"

#define private public
#define protected public
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsVerifyRunner.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPExecutor.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPSerialization.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPTransport.h"
#undef protected
#undef private
#include "rtp_llm/cpp/utils/DeviceTensorUtils.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace py = pybind11;

namespace rtp_llm {

void registerExecCtxOps(pybind11::module& m);

namespace {

class PPCpuSmokeTest: public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        rtp_llm::initLogger();
        interpreter_ = std::make_unique<py::scoped_interpreter>();
        py::exec(R"(
import os, sys
sys.path = [p for p in sys.path if not os.path.isdir(os.path.join(p, "nvidia"))]
sys.modules['_hashlib'] = None
import torch
)");
        static py::module_::module_def comm_mod_def;
        auto comm_mod = py::module_::create_extension_module("_pp_cpu_comm_test", nullptr, &comm_mod_def);
        registerExecCtxOps(comm_mod);
        py::module_::import("sys").attr("modules")["_pp_cpu_comm_test"] = comm_mod;
    }

    static void TearDownTestSuite() {
        interpreter_.reset();
    }

    void SetUp() override {
        previous_factory_              = PPExecutor::test_model_factory;
        PPExecutor::test_model_factory = nullptr;
    }

    void TearDown() override {
        PPExecutor::test_model_factory = std::move(previous_factory_);
    }

    static EngineInitParams makePPParams(int pp_rank, int pp_size) {
        ModelConfig model_config{};
        model_config.num_layers                = pp_size;
        model_config.hidden_size               = 4;
        model_config.vocab_size                = 32;
        model_config.input_vocab_size          = 32;
        model_config.max_seq_len               = 16;
        model_config.attn_config.head_num      = 2;
        model_config.attn_config.kv_head_num   = 2;
        model_config.attn_config.size_per_head = 2;

        ParallelismConfig parallelism_config{};
        parallelism_config.pp_size               = pp_size;
        parallelism_config.pp_rank               = pp_rank;
        parallelism_config.pp_stage_layer_counts = std::vector<int64_t>(pp_size, 1);
        parallelism_config.tp_size               = 1;
        parallelism_config.tp_rank               = 0;
        parallelism_config.world_size            = pp_size;
        parallelism_config.world_rank            = pp_rank;
        parallelism_config.local_world_size      = pp_size;
        parallelism_config.local_rank            = pp_rank;

        EngineInitParams params;
        params.model_id           = 0;
        params.model_config_      = model_config;
        params.parallelism_config = parallelism_config;
        params.py_model           = py::none();
        params.py_sp_model        = py::none();
        return params;
    }

    static void registerInProcessCpuComm() {
        py::exec(R"(
from collections import defaultdict
import _pp_cpu_comm_test as comm

class _DummyWork:
    def __init__(self, fn=None, completed=False):
        self._fn = fn
        self._done = completed
    def wait(self):
        if self._fn is not None:
            self._fn()
        self._done = True
    def is_completed(self):
        return self._done

_queues = defaultdict(list)

def _isend(tensor, peer, group_name):
    _queues[group_name].append((tensor.clone(), peer))
    return _DummyWork(completed=True)

def _irecv(tensor, peer, group_name):
    src, _ = _queues[group_name].pop(0)
    def _apply():
        tensor.copy_(src)
    return _DummyWork(_apply, completed=False)

def _allgather(recv_list, mode, send_list, inplace):
    if not send_list:
        for t in recv_list:
            half = t.numel() // 2
            t[half:].copy_(t[:half])

def _noop(*args, **kwargs):
    return None

comm.register_comm_ops(_noop, _noop, _allgather, _isend, _irecv)
)");
    }

    inline static std::unique_ptr<py::scoped_interpreter> interpreter_;
    PPExecutor::ModelFactory                              previous_factory_;
};

class CpuNoopModel: public ModelBase {
public:
    GptModelOutputs forward(const GptModelInputs&) override {
        return GptModelOutputs{};
    }
};

class StubSpecVerifyProcessor: public BaseLogitsProcessor {
public:
    StubSpecVerifyProcessor(int masked_token, int cap): masked_token_(masked_token), cap_(cap) {}

    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t) override {
        return std::nullopt;
    }

    MtpProcessorCapability mtpCapability() const override {
        return {MtpProcessorMode::SPEC_VERIFY, "pp cpu smoke stub"};
    }

    ErrorResult<int> prepareSpeculative(const SpecLogitsProcessorRequest& request) override {
        for (int row = 0; row <= request.propose_step; ++row) {
            int32_t* row_ptr = request.bitmask_cpu_out + static_cast<size_t>(row) * request.bitmask_size_int32;
            row_ptr[masked_token_ / 32] &= ~(1 << (masked_token_ % 32));
        }
        return ErrorResult<int>(static_cast<int>(cap_));
    }

private:
    int masked_token_;
    int cap_;
};

TEST_F(PPCpuSmokeTest, PPExecutorConstructsValidatesAndDestructsWithoutCuda) {
    PPExecutor::test_model_factory = [](const GptModelInitParams&) {
        return std::make_unique<CpuNoopModel>();
    };

    const auto stage0_params = makePPParams(/*pp_rank=*/0, /*pp_size=*/2);
    {
        PPExecutor warmup_executor(stage0_params, /*cache_manager=*/nullptr, /*warm_up=*/true);
        warmup_executor.validateConfig(stage0_params);
        warmup_executor.waitLastRun();
    }

    const auto stage1_params = makePPParams(/*pp_rank=*/1, /*pp_size=*/2);
    {
        PPExecutor runtime_executor(stage1_params, /*cache_manager=*/nullptr, /*warm_up=*/false);
        runtime_executor.validateConfig(stage1_params);
        runtime_executor.waitLastRun();
        EXPECT_NE(runtime_executor.transport_, nullptr);
    }
}

TEST_F(PPCpuSmokeTest, TorchDistributedPPTransportTransfersCpuTensorsWithoutCuda) {
    registerInProcessCpuComm();

    TorchDistributedPPTransport transport(/*previous_rank=*/0, /*next_rank=*/1);
    const auto                  sent     = torch::tensor({1.5f, -2.25f, 3.0f}, torch::kFloat32);
    auto                        received = torch::zeros_like(sent);

    auto send_ticket = transport.asyncSend(sent, kPPCpuGroupName);
    auto recv_ticket = transport.asyncReceive(received, kPPCpuGroupName);
    ASSERT_NE(send_ticket, nullptr);
    ASSERT_NE(recv_ticket, nullptr);
    send_ticket->wait();
    recv_ticket->wait();
    EXPECT_TRUE(torch::equal(received, sent));
}

TEST_F(PPCpuSmokeTest, PPExecutorConstructsWithMtpAndKeepsModelInputOnCpu) {
    PPExecutor::test_model_factory = [](const GptModelInitParams&) {
        return std::make_unique<CpuNoopModel>();
    };

    auto stage1_params                      = makePPParams(/*pp_rank=*/1, /*pp_size=*/2);
    stage1_params.sp_config.type            = SP_TYPE_MTP;
    stage1_params.sp_config.gen_num_per_cycle = 2;

    auto mtp_vec = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
    auto draft_params = std::make_unique<EngineInitParams>(stage1_params);
    mtp_vec->push_back(std::move(draft_params));
    ProposeModelEngineInitParams propose_params(SP_TYPE_MTP, /*gen_num_per_circle=*/2, std::move(mtp_vec));

    PPExecutor executor(
        stage1_params, /*cache_manager=*/nullptr, /*warm_up=*/false, nullptr, nullptr, &propose_params);
    executor.validateConfig(stage1_params);
    EXPECT_TRUE(executor.sp_enabled_);
    EXPECT_NE(executor.spec_logits_verify_runner_, nullptr);
    EXPECT_NE(executor.speculative_sampler_, nullptr);
    EXPECT_NE(executor.fast_topk_sampler_, nullptr);
    EXPECT_NE(executor.draft_model_, nullptr);

    GptModelInputs model_input;
    const auto     mm_feat  = torch::tensor({{1.0f, 2.0f}}, torch::kFloat32);
    const auto     mm_extra = torch::tensor({{3.0f, 4.0f}}, torch::kFloat32);
    model_input.multimodal_features = std::vector<torch::Tensor>{mm_feat};
    model_input.mm_extra_input      = std::vector<torch::Tensor>{mm_extra};
    executor.ensureModelInputOnGpu(model_input);

    ASSERT_TRUE(model_input.multimodal_features.has_value());
    ASSERT_EQ(model_input.multimodal_features->size(), 1u);
    ASSERT_TRUE(model_input.mm_extra_input.has_value());
    ASSERT_EQ(model_input.mm_extra_input->size(), 1u);
#if !USING_CUDA && !USING_ROCM
    EXPECT_TRUE(model_input.multimodal_features->at(0).device().is_cpu());
    EXPECT_TRUE(model_input.mm_extra_input->at(0).device().is_cpu());
#endif
    EXPECT_TRUE(torch::equal(model_input.multimodal_features->at(0).cpu(), mm_feat));
    EXPECT_TRUE(torch::equal(model_input.mm_extra_input->at(0).cpu(), mm_extra));
}

TEST_F(PPCpuSmokeTest, PPExecutorAsyncSendReceiveAndReapActivationsWithoutCuda) {
    registerInProcessCpuComm();
    PPExecutor::test_model_factory = [](const GptModelInitParams&) {
        return std::make_unique<CpuNoopModel>();
    };

    const auto stage0_params = makePPParams(/*pp_rank=*/0, /*pp_size=*/2);
    const auto stage1_params = makePPParams(/*pp_rank=*/1, /*pp_size=*/2);
    PPExecutor stage0(stage0_params, /*cache_manager=*/nullptr, /*warm_up=*/false);
    PPExecutor stage1(stage1_params, /*cache_manager=*/nullptr, /*warm_up=*/false);

    PPIntermediateTensors sent;
    sent.tensors.emplace("hidden_states", torch::tensor({{1.0f, -2.0f, 3.5f, 4.25f}}, torch::kFloat32));
    sent.tensors.emplace("residual", torch::tensor({{0.5f, 1.5f}}, torch::kBFloat16));

    stage0.asyncSendTensors(sent, stage0.slots_[0].activation_sends);
    EXPECT_FALSE(stage0.slots_[0].activation_sends.empty());

    const auto received = stage1.receiveTensors();
    ASSERT_EQ(received.tensors.size(), 2u);
#if !USING_CUDA && !USING_ROCM
    EXPECT_TRUE(received.tensors.at("hidden_states").device().is_cpu());
    EXPECT_TRUE(received.tensors.at("residual").device().is_cpu());
#endif
    EXPECT_TRUE(torch::equal(received.tensors.at("hidden_states").cpu(), sent.tensors.at("hidden_states")));
    EXPECT_TRUE(torch::equal(received.tensors.at("residual").cpu(), sent.tensors.at("residual")));

    stage0.reapCompletedActivationSends();
    EXPECT_TRUE(stage0.slots_[0].activation_sends.empty());
}

TEST_F(PPCpuSmokeTest, PPExecutorStage1ProcessesSkipRunShutdownAndFinishesWithoutCuda) {
    registerInProcessCpuComm();
    PPExecutor::test_model_factory = [](const GptModelInitParams&) {
        return std::make_unique<CpuNoopModel>();
    };

    const auto stage1_params = makePPParams(/*pp_rank=*/1, /*pp_size=*/2);
    PPExecutor stage1(stage1_params, /*cache_manager=*/nullptr, /*warm_up=*/false);

    PPExecutionPlan plan;
    plan.model_input.skip_run = true;
    plan.model_input.shutdown = true;
    const auto plan_payload   = pp_serialization::serializePlan(plan);

    TorchDistributedPPTransport sender(/*previous_rank=*/0, /*next_rank=*/1);
    const auto                  size_t_tensor = torch::tensor({plan_payload.numel()}, torch::kInt64);
    sender.asyncSend(size_t_tensor, kPPCpuGroupName)->wait();
    sender.asyncSend(plan_payload, kPPCpuGroupName)->wait();

    EXPECT_TRUE(stage1.finish().ok());
    EXPECT_TRUE(stage1.stopped_);
}

TEST_F(PPCpuSmokeTest, SpecLogitsVerifyRunnerLeavesReadyEventNullWithoutCuda) {
    constexpr size_t kVocab = 64;
    auto             proc   = std::make_shared<StubSpecVerifyProcessor>(/*masked_token=*/33, /*cap=*/1);

    SpecLogitsVerifyRunner::LaunchTask task;
    task.total_streams = 1;
    task.propose_step  = 2;
    task.vocab_size    = kVocab;
    task.draft_tokens  = torch::tensor({{4, 5}}, torch::kInt32);
    task.active.push_back({proc, /*stream_idx=*/0});

    SpecLogitsVerifyRunner runner;
    const auto             result = runner.run(task);
    ASSERT_TRUE(result.has_active_processor);
    ASSERT_EQ(result.processor_errors.size(), 1u);
    EXPECT_FALSE(result.processor_errors[0].has_value());
    EXPECT_EQ(result.spec_cap_cpu.item<int32_t>(), 1);
    EXPECT_TRUE(result.packed_allow_mask_cpu_lifetime.defined());
#if !USING_CUDA
    EXPECT_EQ(result.ready_event, nullptr);
    EXPECT_EQ(result.consumed_event, nullptr);
    auto logits = torch::zeros({3, static_cast<int64_t>(kVocab)}, torch::kFloat32);
    SpecLogitsVerifyRunner::applyMaskToLogits(logits, result, kVocab);
    for (int64_t row = 0; row < 3; ++row) {
        EXPECT_EQ(logits[row][33].item<float>(), -std::numeric_limits<float>::max());
        EXPECT_EQ(logits[row][32].item<float>(), 0.0f);
    }
#endif
}

TEST_F(PPCpuSmokeTest, CacheConfigCreatorSynchronizeBlockNumMultiRankWithoutCuda) {
    registerInProcessCpuComm();

    ParallelismConfig parallelism_config{};
    parallelism_config.tp_size          = 2;
    parallelism_config.tp_rank          = 0;
    parallelism_config.pp_size          = 1;
    parallelism_config.pp_rank          = 0;
    parallelism_config.world_size       = 2;
    parallelism_config.world_rank       = 0;
    parallelism_config.local_world_size = 2;
    parallelism_config.local_rank       = 0;

    const auto cache_config = test::makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/16, /*tokens_per_block=*/4, DataType::TYPE_FP16);
    EXPECT_EQ(CacheConfigCreator::synchronizeBlockNum(/*candidate_block_num=*/16, parallelism_config, cache_config),
              16u);
}

}  // namespace
}  // namespace rtp_llm
