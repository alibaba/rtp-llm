#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "torch/all.h"
#include "gtest/gtest.h"

#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpCompute.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpDevicePrepareKernels.h"
#include "rtp_llm/cpp/testing/TestBase.h"

using namespace std;

namespace rtp_llm {

template<typename T>
std::vector<T> toVec(const torch::Tensor& t) {
    auto c = t.is_cuda() ? t.cpu().contiguous() : t.contiguous();
    return std::vector<T>(c.data_ptr<T>(), c.data_ptr<T>() + c.numel());
}

class MtpComputeTest: public DeviceTestBase {};

#if USING_CUDA
namespace {

/** Keep GPU work pending until the test releases it; timeout also drains a failing test. */
class CudaStreamGate {
public:
    explicit CudaStreamGate(const torch::Stream& stream): stream_(stream) {
        const auto error = cudaLaunchHostFunc(
            cuda_graph::toGraphStream(stream).stream(),
            [](void* arg) {
                auto&                        gate = *static_cast<CudaStreamGate*>(arg);
                std::unique_lock<std::mutex> lock(gate.mutex_);
                gate.entered_ = true;
                gate.cv_.notify_all();
                gate.timed_out_ = !gate.cv_.wait_for(lock, std::chrono::seconds(10), [&] { return gate.released_; });
            },
            this);
        TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
    }

    ~CudaStreamGate() {
        release();
        stream_.synchronize();
    }

    bool waitUntilEntered() {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(5), [&] { return entered_; });
    }

    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        released_ = true;
        cv_.notify_all();
    }

    bool timedOut() const {
        return timed_out_.load();
    }

private:
    torch::Stream           stream_;
    std::mutex              mutex_;
    std::condition_variable cv_;
    bool                    entered_  = false;
    bool                    released_ = false;
    std::atomic<bool>       timed_out_{false};
};

/** Sampling values are fixed so only the real cap, transfer and event protocol is under test. */
class CapInputSampler: public speculative::SpeculativeSampler {
public:
    CapInputSampler(): speculative::SpeculativeSampler({}, 2) {
        tokens_  = torch::tensor({{1, 2, 10}}, torch::kInt32).cuda();
        lengths_ = torch::tensor({3}, torch::kInt32).cuda();
    }

    speculative::SpeculativeSamplerOutput
    forward(const speculative::SpeculativeSamplingParams&, SamplerOutput&, SamplerOutput&, size_t = 0) override {
        speculative::SpeculativeSamplerOutput output;
        output.accept_tokens = tokens_;
        output.accept_len    = lengths_;
        return output;
    }

private:
    torch::Tensor tokens_;
    torch::Tensor lengths_;
};

class RoundCapProcessor: public BaseLogitsProcessor {
public:
    explicit RoundCapProcessor(int cap): cap_(cap) {}
    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t) override {
        return std::nullopt;
    }
    MtpProcessorCapability mtpCapability() const override {
        return {MtpProcessorMode::SPEC_VERIFY, "round cap test"};
    }
    ErrorResult<int> prepareSpeculative(const SpecLogitsProcessorRequest&) override {
        ++calls;
        return ErrorResult<int>(static_cast<int>(cap_));
    }
    std::atomic<int> calls{0};

private:
    int cap_;
};

speculative::SpeculativeSamplerOutput consumeCap(const torch::Stream&                        stream,
                                                 CapInputSampler&                            sampler,
                                                 SamplerOutput&                              target,
                                                 const SpecLogitsVerifyRunner::LaunchResult& result) {
    cuda_graph::GraphStreamGuard          guard(cuda_graph::toGraphStream(stream));
    SamplerOutput                         draft;
    speculative::SpeculativeSamplerOutput output;
    mtp::runRejectionSampling(sampler, {}, draft, target, result, output);
    return output;
}

void expectCappedOutput(const speculative::SpeculativeSamplerOutput& output, int cap) {
    output.transfer_done_event->synchronize();
    const std::vector<int32_t> tokens = cap == 0 ? std::vector<int32_t>{8, 2, 10} : std::vector<int32_t>{1, 9, 10};
    EXPECT_EQ(toVec<int32_t>(output.accept_len_cpu), (std::vector<int32_t>{cap + 1}));
    EXPECT_EQ(toVec<int32_t>(output.accept_len), (std::vector<int32_t>{cap + 1}));
    EXPECT_EQ(toVec<int32_t>(output.accept_tokens_cpu), tokens);
    EXPECT_EQ(toVec<int32_t>(output.accept_tokens), tokens);
}

}  // namespace

TEST_F(MtpComputeTest, RejectionWaitsForCapProducedOnAnotherStream) {
    const auto producer = cuda_graph::graphGetStreamFromPool(false);
    const auto consumer = cuda_graph::graphGetStreamFromPool(false);
    ASSERT_NE(producer, consumer);
    CapInputSampler sampler;
    SamplerOutput   target;
    target.token_ids = torch::tensor({{8}, {9}, {10}}, torch::kInt32).cuda();
    SpecLogitsVerifyRunner::LaunchResult result;
    result.spec_cap_gpu   = torch::tensor({1}, torch::kInt32).cuda();
    result.ready_event    = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    result.consumed_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    {
        cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(producer));
        /** Load the producer kernel and initialize its event before holding GPU work pending. */
        result.spec_cap_gpu.fill_(1);
        result.ready_event->record(producer);
    }
    cuda_graph::graphDeviceSynchronize();
    /** Warm allocator/kernel paths before blocking a stream; setup sync is outside the tested interval. */
    consumeCap(consumer, sampler, target, result).transfer_done_event->synchronize();

    CudaStreamGate gate(producer);
    ASSERT_TRUE(gate.waitUntilEntered());
    {
        cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(producer));
        result.spec_cap_gpu.fill_(0);
        result.ready_event->record(producer);
    }
    std::promise<void> started;
    auto               completed = std::async(std::launch::async, [&] {
        started.set_value();
        auto output = consumeCap(consumer, sampler, target, result);
        output.transfer_done_event->synchronize();
        return output;
    });
    started.get_future().wait();
    EXPECT_EQ(completed.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
    gate.release();
    expectCappedOutput(completed.get(), 0);
    EXPECT_FALSE(gate.timedOut());
}

TEST_F(MtpComputeTest, RejectionConsumptionProtectsRunnerBuffersAcrossRounds) {
    const auto producer = cuda_graph::graphGetStreamFromPool(false);
    const auto consumer = cuda_graph::graphGetStreamFromPool(false);
    ASSERT_NE(producer, consumer);
    CapInputSampler sampler;
    SamplerOutput   target;
    target.token_ids                                   = torch::tensor({{8}, {9}, {10}}, torch::kInt32).cuda();
    auto                               first_processor = std::make_shared<RoundCapProcessor>(1);
    auto                               next_processor  = std::make_shared<RoundCapProcessor>(0);
    SpecLogitsVerifyRunner::LaunchTask task;
    task.total_streams = 1;
    task.propose_step  = 2;
    task.vocab_size    = 16;
    task.draft_tokens  = torch::tensor({{1, 2}}, torch::kInt32);
    task.active        = {{first_processor, 0}};
    SpecLogitsVerifyRunner runner;
    auto                   produce = [&](const SpecLogitsVerifyRunner::LaunchTask& input) {
        cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(producer));
        return runner.run(input);
    };
    cuda_graph::graphDeviceSynchronize();
    auto warmup = produce(task);
    consumeCap(consumer, sampler, target, warmup).transfer_done_event->synchronize();
    auto first = produce(task);
    first.ready_event->synchronize();
    const auto* cpu_storage = first.spec_cap_cpu.data_ptr();
    const auto* gpu_storage = first.spec_cap_gpu.data_ptr();

    CudaStreamGate gate(consumer);
    ASSERT_TRUE(gate.waitUntilEntered());
    auto first_output = consumeCap(consumer, sampler, target, first);
    EXPECT_FALSE(first.consumed_event->query());
    auto next_task   = task;
    next_task.active = {{next_processor, 0}};
    std::promise<void> started;
    auto               next = std::async(std::launch::async, [&] {
        started.set_value();
        return produce(next_task);
    });
    started.get_future().wait();
    EXPECT_EQ(next.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
    EXPECT_EQ(next_processor->calls.load(), 0);
    gate.release();
    auto second = next.get();
    expectCappedOutput(first_output, 1);
    EXPECT_EQ(second.spec_cap_cpu.data_ptr(), cpu_storage);
    EXPECT_EQ(second.spec_cap_gpu.data_ptr(), gpu_storage);
    expectCappedOutput(consumeCap(consumer, sampler, target, second), 0);
    EXPECT_EQ(first_processor->calls.load(), 2);
    EXPECT_EQ(next_processor->calls.load(), 1);
    EXPECT_FALSE(gate.timedOut());
}
#endif

TEST_F(MtpComputeTest, DSparkPublicationReportsPeerFailureAfterBothLocalWaits) {
    struct PublicationModel: public ModelBase {
        GptModelOutputs forward(const GptModelInputs&) override {
            return {};
        }

        std::string waitCacheStorePublication() override {
            ++wait_count;
            return {};
        }

        int wait_count = 0;
    };

    PublicationModel  target;
    PublicationModel  draft;
    ParallelismConfig parallelism_config;
    parallelism_config.tp_size = 2;
    torch::Tensor status;
    int           reductions = 0;
    const auto    error      = mtp::finishDSparkCachePublication(
        &target, &draft, parallelism_config, cuda_graph::graphGetCurrentStream(), status, [&](bool local_ok) {
            EXPECT_EQ(target.wait_count, 1);
            EXPECT_EQ(draft.wait_count, 1);
            EXPECT_TRUE(local_ok);
            ++reductions;
            /** Local publication succeeded, but another TP rank failed. */
            return false;
        });

    EXPECT_EQ(reductions, 1);
    EXPECT_FALSE(error.empty());
}

TEST_F(MtpComputeTest, SharedHiddenOverridePreservesViewsAndFallbacks) {
    struct RecordingHiddenModel: public ModelBase {
        GptModelOutputs forward(const GptModelInputs&) override {
            return {};
        }

        torch::Tensor getMtpTargetHiddenStates(int64_t rows) override {
            requests.push_back(rows);
            if (throw_on_access) {
                throw std::runtime_error("MTP hidden accessor failed");
            }
            if (!buffer.defined() || buffer.numel() == 0) {
                return buffer;
            }
            return buffer.narrow(0, 0, rows < 0 ? local_rows : rows);
        }

        torch::Tensor        buffer;
        std::vector<int64_t> requests;
        int64_t              local_rows      = 2;
        bool                 throw_on_access = false;
    };

    for (bool device_input : {false, true}) {
        SCOPED_TRACE(device_input);
        const auto           device  = device_input ? torch::kCUDA : torch::kCPU;
        auto                 options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        RecordingHiddenModel model;
        model.buffer        = torch::arange(48, options).reshape({8, 6}).slice(1, 1, 5, 2);
        auto       fallback = torch::arange(24, options.dtype(torch::kFloat64)).reshape({4, 6}).slice(1, 1, 5, 2);
        const auto fallback_before = fallback.clone();

        GptModelOutputs output;
        output.all_hidden_states = fallback;
        mtp::maybeOverrideLastHiddenWithMtpBuffer(output, model, 3);
        auto resolved = output.all_hidden_states;
        EXPECT_EQ(model.requests, (std::vector<int64_t>{3}));
        EXPECT_EQ(resolved.sizes().vec(), (std::vector<int64_t>{3, 2}));
        EXPECT_EQ(resolved.strides().vec(), model.buffer.strides().vec());
        EXPECT_EQ(resolved.storage_offset(), model.buffer.storage_offset());
        EXPECT_EQ(resolved.scalar_type(), model.buffer.scalar_type());
        EXPECT_EQ(resolved.device(), model.buffer.device());
        EXPECT_EQ(resolved.data_ptr(), model.buffer.data_ptr());
        EXPECT_TRUE(torch::equal(resolved, model.buffer.narrow(0, 0, 3)));

        /** Fake draft execution writes in place and must retain the model buffer alias. */
        resolved.zero_();
        EXPECT_TRUE(torch::equal(model.buffer.narrow(0, 0, 3), torch::zeros_like(resolved)));
        EXPECT_TRUE(torch::equal(fallback, fallback_before));

        GptModelOutputs cp_output;
        mtp::maybeOverrideLastHiddenWithMtpBuffer(cp_output, model, -1);
        const auto& cp_hidden = cp_output.all_hidden_states;
        EXPECT_EQ(cp_hidden.sizes().vec(), (std::vector<int64_t>{2, 2}));
        EXPECT_EQ(cp_hidden.data_ptr(), model.buffer.data_ptr());
        EXPECT_EQ(model.requests, (std::vector<int64_t>{3, -1}));

        /* hidden_rows=0 takes the row count from a nonempty fallback and skips the getter otherwise. */
        model.requests.clear();
        GptModelOutputs inferred;
        mtp::maybeOverrideLastHiddenWithMtpBuffer(inferred, model, 0);
        EXPECT_TRUE(model.requests.empty());
        EXPECT_FALSE(inferred.all_hidden_states.defined());

        inferred.all_hidden_states = torch::empty({0, 2}, options);
        mtp::maybeOverrideLastHiddenWithMtpBuffer(inferred, model, 0);
        EXPECT_TRUE(model.requests.empty());
        EXPECT_EQ(inferred.all_hidden_states.numel(), 0);

        inferred.all_hidden_states = torch::zeros({3, 2}, options);
        mtp::maybeOverrideLastHiddenWithMtpBuffer(inferred, model, 0);
        EXPECT_EQ(model.requests, (std::vector<int64_t>{3}));
        EXPECT_EQ(inferred.all_hidden_states.sizes().vec(), (std::vector<int64_t>{3, 2}));
        EXPECT_EQ(inferred.all_hidden_states.data_ptr(), model.buffer.data_ptr());

        /* An explicit row count wins over a smaller fallback. */
        model.requests.clear();
        GptModelOutputs counted;
        counted.all_hidden_states = torch::zeros({2, 2}, options);
        mtp::maybeOverrideLastHiddenWithMtpBuffer(counted, model, 4);
        EXPECT_EQ(model.requests, (std::vector<int64_t>{4}));
        EXPECT_EQ(counted.all_hidden_states.sizes().vec(), (std::vector<int64_t>{4, 2}));
        EXPECT_EQ(counted.all_hidden_states.data_ptr(), model.buffer.data_ptr());

        for (const auto& missing : {torch::Tensor(), torch::empty({0, 2}, options)}) {
            model.buffer             = missing;
            output.all_hidden_states = fallback;
            mtp::maybeOverrideLastHiddenWithMtpBuffer(output, model, 3);
            EXPECT_EQ(output.all_hidden_states.unsafeGetTensorImpl(), fallback.unsafeGetTensorImpl());
            EXPECT_TRUE(torch::equal(output.all_hidden_states, fallback_before));
            cp_output.all_hidden_states = torch::Tensor();
            mtp::maybeOverrideLastHiddenWithMtpBuffer(cp_output, model, -1);
            EXPECT_FALSE(cp_output.all_hidden_states.defined());

            /* The default row count still queries the getter with the fallback's rows. */
            model.requests.clear();
            GptModelOutputs defaulted;
            defaulted.all_hidden_states = fallback;
            mtp::maybeOverrideLastHiddenWithMtpBuffer(defaulted, model);
            EXPECT_EQ(model.requests, (std::vector<int64_t>{4}));
            EXPECT_EQ(defaulted.all_hidden_states.unsafeGetTensorImpl(), fallback.unsafeGetTensorImpl());
        }

        model.throw_on_access    = true;
        output.all_hidden_states = fallback;
        EXPECT_THROW(mtp::maybeOverrideLastHiddenWithMtpBuffer(output, model, 3), std::runtime_error);
        EXPECT_EQ(output.all_hidden_states.unsafeGetTensorImpl(), fallback.unsafeGetTensorImpl());
        EXPECT_TRUE(torch::equal(fallback, fallback_before));

        /** A graph replay's explicit output must win even when the model-side getter is stale or unavailable. */
        model.requests.clear();
        const auto explicit_hidden = fallback.narrow(0, 1, 3);
        for (int64_t rows : {3, -1}) {
            output.all_hidden_states        = torch::Tensor();
            output.mtp_target_hidden_states = explicit_hidden;
            mtp::maybeOverrideLastHiddenWithMtpBuffer(output, model, rows);
            EXPECT_EQ(output.all_hidden_states.unsafeGetTensorImpl(), explicit_hidden.unsafeGetTensorImpl());
            EXPECT_TRUE(model.requests.empty());
        }
        EXPECT_ANY_THROW(mtp::maybeOverrideLastHiddenWithMtpBuffer(output, model, 2));
        EXPECT_TRUE(model.requests.empty());
    }
}

TEST_F(MtpComputeTest, PrefillShiftsTokensAndPositionsWithoutMutatingSourceInputs) {
    const auto host_options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
    for (const auto& options : {host_options, host_options.pinned_memory(true), host_options.device(torch::kCUDA)}) {
        for (bool positions_on_device : {false, true}) {
            const auto position_options = positions_on_device ? host_options.device(torch::kCUDA) :
                                                               host_options.pinned_memory(options.pinned_memory());
            SCOPED_TRACE(::testing::Message() << "device=" << options.device()
                                             << " pinned=" << options.pinned_memory()
                                             << " positions_on_device=" << positions_on_device);
            GptModelInputs draft_input;
            draft_input.combo_tokens       = torch::tensor({11, 21, 22}, options);
            draft_input.input_lengths      = torch::tensor({1, 2}, options);
            draft_input.prefix_lengths     = torch::tensor({0, 16}, options);
            draft_input.combo_position_ids = torch::tensor({5, 6, 7, 10, 11, 12, 11, 12, 13}, position_options);
            const auto tokens_alias        = draft_input.combo_tokens;
            const auto positions_alias     = draft_input.combo_position_ids;
            const auto sampled_tokens      = torch::tensor({{-1, 12}, {-1, 23}}, torch::kInt32).cuda();
            const auto next_positions      = torch::tensor({6, 7, 8, 12, 13, 14}, position_options);
            const auto hidden_states       = torch::arange(6, torch::kFloat32).reshape({3, 2}).cuda();
            TensorHolder holder;

            mtp::prepareDraftPrefillAfterTargetPrefill(
                draft_input, hidden_states, sampled_tokens, next_positions, 3, holder);

            EXPECT_EQ(toVec<int32_t>(draft_input.combo_tokens), (std::vector<int32_t>{12, 22, 23}));
            EXPECT_EQ(toVec<int32_t>(draft_input.combo_position_ids),
                      (std::vector<int32_t>{6, 7, 8, 11, 12, 13, 12, 13, 14}));
            EXPECT_TRUE(draft_input.combo_tokens.is_cuda());
            EXPECT_EQ(draft_input.combo_position_ids.is_cuda(), options.device().is_cuda() || positions_on_device);
            if (draft_input.combo_position_ids.is_cpu()) {
                EXPECT_TRUE(draft_input.combo_position_ids.is_pinned());
            }
            EXPECT_EQ(draft_input.input_lengths.is_cuda(), options.device().is_cuda());
            EXPECT_EQ(draft_input.prefix_lengths.is_cuda(), options.device().is_cuda());
            EXPECT_EQ(toVec<int32_t>(draft_input.input_lengths), (std::vector<int32_t>{1, 2}));
            EXPECT_EQ(toVec<int32_t>(draft_input.prefix_lengths), (std::vector<int32_t>{0, 16}));
            EXPECT_EQ(draft_input.last_hidden_states.data_ptr(), hidden_states.data_ptr());
            EXPECT_EQ(toVec<int32_t>(tokens_alias), (std::vector<int32_t>{11, 21, 22}));
            EXPECT_EQ(toVec<int32_t>(positions_alias), (std::vector<int32_t>{5, 6, 7, 10, 11, 12, 11, 12, 13}));
            EXPECT_EQ(toVec<int32_t>(sampled_tokens), (std::vector<int32_t>{-1, 12, -1, 23}));
        }
    }
}

#if USING_CUDA
TEST_F(MtpComputeTest, PrefillSubmitsBeforeSampledTokensAreReady) {
    const auto producer = cuda_graph::graphGetStreamFromPool(false);
    const auto consumer = cuda_graph::graphGetStreamFromPool(false);
    ASSERT_NE(producer, consumer);
    GptModelInputs source;
    source.combo_tokens   = torch::tensor({10, 11, 12, 20, 21}, torch::kInt32).cuda();
    source.input_lengths  = torch::tensor({3, 2}, torch::kInt32);
    source.prefix_lengths = torch::tensor({0, 8}, torch::kInt32);
    auto       sampled     = torch::zeros({2, 1}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
    const auto next_tokens = torch::tensor({{13}, {22}}, torch::kInt32).cuda();
    const auto hidden      = torch::arange(10, torch::kFloat32).reshape({5, 2}).cuda();
    auto       ready       = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    ready->record(producer);
    GptModelInputs draft_input;
    TensorHolder   holder;
    auto prepare = [&] {
        cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(consumer));
        draft_input = source;
        ready->block(consumer);
        mtp::prepareDraftPrefillAfterTargetPrefill(draft_input, hidden, sampled, {}, 1, holder);
    };
    /** Warm allocation and indexing before measuring a dependency on pending sampling. */
    cuda_graph::graphDeviceSynchronize();
    for (int i = 0; i < 2; ++i) {
        prepare();
        consumer.synchronize();
        holder.tensors.clear();
    }

    CudaStreamGate gate(producer);
    ASSERT_TRUE(gate.waitUntilEntered());
    {
        cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(producer));
        sampled.copy_(next_tokens);
        ready->record(producer);
    }
    std::promise<void> started;
    auto               completed = std::async(std::launch::async, [&] {
        started.set_value();
        prepare();
    });
    started.get_future().wait();
    EXPECT_EQ(completed.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    gate.release();
    completed.get();
    consumer.synchronize();
    EXPECT_FALSE(gate.timedOut());
    EXPECT_EQ(toVec<int32_t>(draft_input.combo_tokens), (std::vector<int32_t>{11, 12, 13, 21, 22}));
    EXPECT_TRUE(draft_input.input_lengths.device().is_cpu());
    EXPECT_TRUE(draft_input.prefix_lengths.device().is_cpu());
}
#endif

TEST_F(MtpComputeTest, PrefillAlignsMultimodalFieldsWithShiftedTokens) {
    for (bool device_input : {false, true}) {
        for (bool starts_at_boundary : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << "device_input=" << device_input << " starts_at_boundary=" << starts_at_boundary);
            const auto                 device = device_input ? torch::kCUDA : torch::kCPU;
            const int                  rows   = starts_at_boundary ? 2 : 1;
            const std::vector<int32_t> masks =
                starts_at_boundary ? std::vector<int32_t>{0, 0, 1, 0, 0} : std::vector<int32_t>{1, 0, 1, 1, 0};
            const std::vector<int32_t> types =
                starts_at_boundary ? std::vector<int32_t>{1, 1, 0, 1, 1} : std::vector<int32_t>{0, 1, 0, 0, 1};
            const std::vector<int32_t> locs =
                starts_at_boundary ? std::vector<int32_t>{0, 3} : std::vector<int32_t>{1, 4};
            GptModelInputs target_input;
            target_input.combo_tokens          = torch::tensor({10, 11, 12, 20, 21}, torch::kInt32).to(device);
            target_input.input_lengths         = torch::tensor({3, 2}, torch::kInt32).to(device);
            target_input.text_tokens_mask      = torch::tensor(masks, torch::kInt32).to(device);
            target_input.combo_tokens_type_ids = torch::tensor(types, torch::kInt32).to(device);
            target_input.mm_features_locs      = torch::tensor(locs, torch::kInt32).to(device);
            target_input.multimodal_features   = std::vector<torch::Tensor>{
                torch::arange(rows * 4, torch::kFloat32).reshape({rows, 4}).to(device),
                (torch::arange(rows * 4, torch::kFloat32) + 100).reshape({rows, 4}).to(device)};
            target_input.mm_extra_input =
                std::vector<torch::Tensor>{torch::arange(rows * 8, torch::kFloat32).to(device),
                                           (torch::arange(rows * 8, torch::kFloat32) + 100).to(device)};
            auto         draft_input = target_input;
            auto         sampled     = torch::tensor({{30}, {40}}, torch::kInt32).to(device);
            TensorHolder holder;

            mtp::prepareDraftPrefillAfterTargetPrefill(draft_input, {}, sampled, {}, 1, holder);

            EXPECT_EQ(toVec<int32_t>(draft_input.combo_tokens), (std::vector<int32_t>{11, 12, 30, 21, 40}));
            EXPECT_EQ(toVec<int32_t>(draft_input.text_tokens_mask), (std::vector<int32_t>{0, 1, 1, 0, 1}));
            EXPECT_EQ(toVec<int32_t>(draft_input.combo_tokens_type_ids), (std::vector<int32_t>{1, 0, 0, 1, 0}));
            EXPECT_EQ(toVec<int32_t>(draft_input.mm_features_locs), (std::vector<int32_t>{0, 3}));
            ASSERT_EQ(draft_input.multimodal_features->size(), 2u);
            ASSERT_EQ(draft_input.mm_extra_input->size(), 2u);
            const auto expected_feature =
                starts_at_boundary ? torch::tensor({4.f, 5.f, 6.f, 7.f}) : torch::tensor({0.f, 1.f, 2.f, 3.f});
            const auto expected_extra = starts_at_boundary ?
                                            torch::tensor({4.f, 5.f, 6.f, 7.f, 12.f, 13.f, 14.f, 15.f}) :
                                            torch::tensor({0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f});
            for (size_t i = 0; i < 2; ++i) {
                const auto offset = static_cast<float>(i * 100);
                EXPECT_TRUE(torch::equal(draft_input.multimodal_features->at(i).cpu(),
                                         (expected_feature + offset).reshape({1, 4})));
                EXPECT_TRUE(torch::equal(draft_input.mm_extra_input->at(i).cpu(), expected_extra + offset));
                EXPECT_TRUE(torch::equal(target_input.multimodal_features->at(i).cpu(),
                                         (torch::arange(rows * 4, torch::kFloat32) + offset).reshape({rows, 4})));
                EXPECT_TRUE(torch::equal(target_input.mm_extra_input->at(i).cpu(),
                                         torch::arange(rows * 8, torch::kFloat32) + offset));
            }
            EXPECT_EQ(toVec<int32_t>(target_input.text_tokens_mask), masks);
            EXPECT_EQ(toVec<int32_t>(target_input.combo_tokens_type_ids), types);
            EXPECT_EQ(toVec<int32_t>(target_input.mm_features_locs), locs);
        }
    }
}

TEST_F(MtpComputeTest, PrefillDropsFeaturesRemovedAtRequestStart) {
    for (bool device_input : {false, true}) {
        SCOPED_TRACE(device_input);
        const auto     device = device_input ? torch::kCUDA : torch::kCPU;
        GptModelInputs target_input;
        target_input.combo_tokens          = torch::tensor({10, 20, 21}, torch::kInt32).to(device);
        target_input.input_lengths         = torch::tensor({1, 2}, torch::kInt32).to(device);
        target_input.text_tokens_mask      = torch::tensor({0, 0, 1}, torch::kInt32).to(device);
        target_input.combo_tokens_type_ids = torch::tensor({1, 1, 0}, torch::kInt32).to(device);
        target_input.mm_features_locs      = torch::tensor({0, 1}, torch::kInt32).to(device);
        target_input.multimodal_features   = std::vector<torch::Tensor>{torch::ones({1, 4}, torch::kFloat32).to(device),
                                                                        torch::ones({1, 4}, torch::kFloat32).to(device)};
        target_input.mm_extra_input        = std::vector<torch::Tensor>{torch::ones({8}, torch::kFloat32).to(device),
                                                                        torch::ones({8}, torch::kFloat32).to(device)};
        auto         draft_input           = target_input;
        auto         sampled               = torch::tensor({{30}, {40}}, torch::kInt32).to(device);
        TensorHolder holder;

        mtp::prepareDraftPrefillAfterTargetPrefill(draft_input, {}, sampled, {}, 1, holder);

        EXPECT_EQ(toVec<int32_t>(draft_input.combo_tokens), (std::vector<int32_t>{30, 21, 40}));
        EXPECT_EQ(toVec<int32_t>(draft_input.text_tokens_mask), (std::vector<int32_t>{1, 1, 1}));
        EXPECT_EQ(toVec<int32_t>(draft_input.combo_tokens_type_ids), (std::vector<int32_t>{0, 0, 0}));
        EXPECT_EQ(draft_input.mm_features_locs.numel(), 0);
        EXPECT_TRUE(draft_input.multimodal_features->empty());
        EXPECT_TRUE(draft_input.mm_extra_input->empty());
        EXPECT_EQ(target_input.multimodal_features->size(), 2u);
        EXPECT_EQ(target_input.mm_extra_input->size(), 2u);
        EXPECT_EQ(toVec<int32_t>(target_input.mm_features_locs), (std::vector<int32_t>{0, 1}));
    }
}

TEST_F(MtpComputeTest, DraftPrefillAfterVerifyCompactsDifferentAcceptLengths) {
    for (bool device_input : {false, true}) {
        const auto     device = device_input ? torch::kCUDA : torch::kCPU;
        GptModelInputs verify_input;
        verify_input.is_target_verify    = true;
        verify_input.combo_position_ids  = torch::tensor({10, 11, 12, 20, 21, 22}, torch::kInt32).to(device);
        verify_input.prefix_lengths      = torch::tensor({10, 20}, torch::kInt32).to(device);
        auto          hidden_states      = torch::arange(12, torch::kFloat32).reshape({6, 2}).cuda();
        auto          accepted_lengths   = torch::tensor({1, 3}, torch::kInt32).to(device);
        auto          accepted_token_ids = torch::tensor({{4, 0, 0}, {5, 6, 7}}, torch::kInt32).to(device);
        auto          draft_input        = verify_input;
        speculative::SpeculativeSamplerOutput output;
        output.accept_tokens = accepted_token_ids;
        output.accept_len    = accepted_lengths;
        torch::Tensor hidden_states_d_t;
        TensorHolder  holder;

        mtp::prepareDraftPrefillAfterVerify(draft_input,
                                            hidden_states,
                                            output,
                                            2,
                                            2,
                                            mtp::DraftInputLayout::COMPACT,
                                            1,
                                            hidden_states_d_t,
                                            holder);

        EXPECT_EQ(toVec<int32_t>(draft_input.combo_tokens), (std::vector<int32_t>{4, 5, 6, 7}));
        EXPECT_EQ(toVec<int32_t>(draft_input.input_lengths), (std::vector<int32_t>{1, 3}));
        EXPECT_EQ(toVec<int32_t>(draft_input.lm_output_indexes), (std::vector<int32_t>{0, 3}));
        EXPECT_EQ(toVec<int32_t>(draft_input.combo_position_ids), (std::vector<int32_t>{10, 20, 21, 22}));
        EXPECT_EQ(toVec<int32_t>(draft_input.prefix_lengths), (std::vector<int32_t>{10, 20}));
        EXPECT_TRUE(draft_input.combo_tokens.is_pinned());
        EXPECT_TRUE(draft_input.combo_position_ids.is_pinned());
        EXPECT_FALSE(draft_input.is_target_verify);
        EXPECT_TRUE(torch::equal(
            draft_input.last_hidden_states,
            hidden_states.index_select(
                0, torch::tensor({0, 3, 4, 5}, torch::TensorOptions().dtype(torch::kLong).device(torch::kCUDA)))));
        EXPECT_TRUE(verify_input.is_target_verify);
        EXPECT_EQ(toVec<int32_t>(verify_input.combo_position_ids), (std::vector<int32_t>{10, 11, 12, 20, 21, 22}));
        EXPECT_EQ(toVec<int32_t>(accepted_token_ids), (std::vector<int32_t>{4, 0, 0, 5, 6, 7}));
    }
}

TEST_F(MtpComputeTest, DraftPrefillAfterVerifyRejectsAcceptLengthBatchMismatch) {
    for (int length_count : {1, 3}) {
        SCOPED_TRACE(length_count);
        GptModelInputs draft_input;
        torch::Tensor  hidden_states_d_t;
        TensorHolder   holder;
        auto           hidden_states    = torch::zeros({6, 2});
        auto           accepted_tokens  = torch::zeros({2, 3}, torch::kInt32);
        auto           accepted_lengths = torch::ones({length_count}, torch::kInt32);
        speculative::SpeculativeSamplerOutput output;
        output.accept_tokens = accepted_tokens;
        output.accept_len    = accepted_lengths;

        try {
            mtp::prepareDraftPrefillAfterVerify(draft_input,
                                                hidden_states,
                                                output,
                                                2,
                                                2,
                                                mtp::DraftInputLayout::COMPACT,
                                                1,
                                                hidden_states_d_t,
                                                holder);
            FAIL() << "Expected accept_len batch mismatch";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(std::string(error.what()).find("accept_len batch mismatch"), std::string::npos);
        }
    }
}

TEST_F(MtpComputeTest, DraftPrefillAfterVerifyRejectsInvalidAcceptLengths) {
    for (const auto& lengths : std::vector<std::vector<int32_t>>{{4}, {4, 1}, {1, 4}, {0, 1}}) {
        SCOPED_TRACE(::testing::PrintToString(lengths));
        const auto     batch_size = static_cast<int64_t>(lengths.size());
        GptModelInputs draft_input;
        torch::Tensor  hidden_states_d_t;
        TensorHolder   holder;
        auto           hidden_states    = torch::zeros({batch_size * 3, 2});
        auto           accepted_tokens  = torch::arange(batch_size * 3, torch::kInt32).reshape({batch_size, 3});
        auto           accepted_lengths = torch::tensor(lengths, torch::kInt32);
        speculative::SpeculativeSamplerOutput output;
        output.accept_tokens = accepted_tokens;
        output.accept_len    = accepted_lengths;

        try {
            mtp::prepareDraftPrefillAfterVerify(draft_input,
                                                hidden_states,
                                                output,
                                                batch_size,
                                                2,
                                                mtp::DraftInputLayout::COMPACT,
                                                1,
                                                hidden_states_d_t,
                                                holder);
            FAIL() << "Expected invalid accept_len";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(std::string(error.what()).find("invalid accept_len"), std::string::npos);
        }
    }
}

TEST_F(MtpComputeTest, SharedAcceptedHostViewsPreserveFailedRowPlaceholders) {
    speculative::SpeculativeSamplerOutput output;
    output.accept_tokens     = torch::tensor({{10, 11, 12}, {20, 21, 22}}, torch::kInt32).cuda();
    output.accept_len        = torch::tensor({3, 2}, torch::kInt32).cuda();
    output.accept_tokens_cpu = output.accept_tokens.to(torch::kCPU, true);
    output.accept_len_cpu    = output.accept_len.to(torch::kCPU, true);
    output.transfer_done_event->record(cuda_graph::graphGetCurrentStream());

    auto host = mtp::getHostAcceptedTokens(output);
    EXPECT_EQ(host.token_ids.unsafeGetTensorImpl(), output.accept_tokens_cpu.unsafeGetTensorImpl());
    EXPECT_EQ(host.lengths.unsafeGetTensorImpl(), output.accept_len_cpu.unsafeGetTensorImpl());
    EXPECT_EQ(toVec<int32_t>(host.lengths), (std::vector<int32_t>{3, 2}));

    /** Failed-row placeholders mutate the host mirror; successful rows retain their accepted prefix. */
    host.lengths[1] = 1;
    host.token_ids[1].zero_();
    auto modified_host = mtp::getHostAcceptedTokens(output, false);
    EXPECT_EQ(toVec<int32_t>(modified_host.lengths), (std::vector<int32_t>{3, 1}));
    EXPECT_EQ(toVec<int32_t>(modified_host.token_ids), (std::vector<int32_t>{10, 11, 12, 0, 0, 0}));
    EXPECT_EQ(toVec<int32_t>(output.accept_len), (std::vector<int32_t>{3, 2}));
    EXPECT_EQ(toVec<int32_t>(output.accept_tokens), (std::vector<int32_t>{10, 11, 12, 20, 21, 22}));
}

TEST_F(MtpComputeTest, SharedDraftInputCopiesOnlyMissingMirrors) {
    for (bool has_token_mirror : {false, true}) {
        for (bool has_length_mirror : {false, true}) {
            SCOPED_TRACE(has_token_mirror);
            SCOPED_TRACE(has_length_mirror);
            speculative::SpeculativeSamplerOutput output;
            output.accept_tokens = torch::tensor({{10, 11, 12}, {20, 21, 22}}, torch::kInt32).cuda();
            output.accept_len    = torch::tensor({3, 2}, torch::kInt32).cuda();
            if (has_token_mirror) {
                output.accept_tokens_cpu = torch::tensor({{10, 11, 12}, {0, 0, 0}}, torch::kInt32);
            }
            if (has_length_mirror) {
                output.accept_len_cpu = torch::tensor({3, 1}, torch::kInt32);
            }

            const auto host = mtp::getHostAcceptedTokens(output, false);
            EXPECT_TRUE(host.token_ids.device().is_cpu());
            EXPECT_TRUE(host.lengths.device().is_cpu());
            EXPECT_EQ(toVec<int32_t>(host.token_ids),
                      has_token_mirror ? (std::vector<int32_t>{10, 11, 12, 0, 0, 0}) :
                                         (std::vector<int32_t>{10, 11, 12, 20, 21, 22}));
            EXPECT_EQ(toVec<int32_t>(host.lengths),
                      has_length_mirror ? (std::vector<int32_t>{3, 1}) : (std::vector<int32_t>{3, 2}));
            if (has_token_mirror) {
                EXPECT_EQ(host.token_ids.unsafeGetTensorImpl(), output.accept_tokens_cpu.unsafeGetTensorImpl());
            }
            if (has_length_mirror) {
                EXPECT_EQ(host.lengths.unsafeGetTensorImpl(), output.accept_len_cpu.unsafeGetTensorImpl());
            }

            GptModelInputs draft_input;
            torch::Tensor  hidden_states_d_t;
            TensorHolder   holder;
            mtp::prepareDraftPrefillAfterVerify(draft_input,
                                                torch::arange(12, torch::kFloat32).reshape({6, 2}),
                                                output,
                                                2,
                                                2,
                                                mtp::DraftInputLayout::COMPACT,
                                                1,
                                                hidden_states_d_t,
                                                holder);
            std::vector<int32_t> expected_tokens{10, 11, 12, has_token_mirror ? 0 : 20};
            if (!has_length_mirror) {
                expected_tokens.push_back(has_token_mirror ? 0 : 21);
            }
            EXPECT_EQ(toVec<int32_t>(draft_input.combo_tokens), expected_tokens);
            EXPECT_EQ(toVec<int32_t>(draft_input.input_lengths),
                      has_length_mirror ? (std::vector<int32_t>{3, 1}) : (std::vector<int32_t>{3, 2}));
            EXPECT_EQ(toVec<int32_t>(draft_input.lm_output_indexes),
                      has_length_mirror ? (std::vector<int32_t>{2, 3}) : (std::vector<int32_t>{2, 4}));
        }
    }
}

#if USING_CUDA
TEST_F(MtpComputeTest, SharedDraftInputWaitsForHostTransferOnlyInCompactLayout) {
    const auto producer = cuda_graph::graphGetStreamFromPool(false);
    const auto consumer = cuda_graph::graphGetStreamFromPool(false);
    ASSERT_NE(producer, consumer);

    for (bool fixed_width : {false, true}) {
        SCOPED_TRACE(fixed_width);
        const auto layout = mtp::selectDraftInputLayout(fixed_width);
        speculative::SpeculativeSamplerOutput output;
        output.accept_tokens     = torch::tensor({{10, 11, 12}}, torch::kInt32).cuda();
        output.accept_len        = torch::tensor({3}, torch::kInt32).cuda();
        output.accept_tokens_cpu = torch::zeros({1, 3}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
        output.accept_len_cpu    = torch::ones({1}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
        /** CPU hidden rows isolate the host-read dependency from unrelated CUDA allocation waits. */
        const auto target_hidden = torch::arange(6, torch::kFloat32).reshape({3, 2});
        GptModelInputs draft_input;
        torch::Tensor  hidden_states_d_t;
        TensorHolder   holder;
        auto prepare = [&] {
            cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(consumer));
            mtp::prepareDraftPrefillAfterVerify(
                draft_input, target_hidden, output, 1, 2, layout, 1, hidden_states_d_t, holder);
        };
        output.transfer_done_event->record(producer);
        /** Warm the event and device indexing paths before holding the producer stream pending. */
        prepare();
        prepare();
        cuda_graph::graphDeviceSynchronize();

        CudaStreamGate gate(producer);
        ASSERT_TRUE(gate.waitUntilEntered());
        {
            cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(producer));
            output.accept_tokens_cpu.copy_(output.accept_tokens, true);
            output.accept_len_cpu.copy_(output.accept_len, true);
            output.transfer_done_event->record(producer);
        }
        std::promise<void> started;
        auto completed = std::async(std::launch::async, [&] {
            started.set_value();
            prepare();
        });
        started.get_future().wait();
        const auto status = completed.wait_for(std::chrono::milliseconds(fixed_width ? 1000 : 200));
        EXPECT_EQ(status, fixed_width ? std::future_status::ready : std::future_status::timeout);
        gate.release();
        completed.get();
        consumer.synchronize();
        EXPECT_FALSE(gate.timedOut());
        EXPECT_EQ(toVec<int32_t>(draft_input.combo_tokens), (std::vector<int32_t>{10, 11, 12}));
        EXPECT_EQ(toVec<int32_t>(draft_input.lm_output_indexes), (std::vector<int32_t>{2}));
        if (fixed_width) {
            EXPECT_TRUE(draft_input.combo_tokens.is_cuda());
            EXPECT_TRUE(draft_input.lm_output_indexes.is_cuda());
        } else {
            EXPECT_EQ(toVec<int32_t>(draft_input.input_lengths), (std::vector<int32_t>{3}));
        }
    }
}

TEST_F(MtpComputeTest, PrefillShiftPreservesHostAliasesWithoutCpuSync) {
    const auto stream = at::cuda::getStreamFromPool();
    CudaStreamGate gate(stream);
    ASSERT_TRUE(gate.waitUntilEntered());

    const auto     host_options     = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
    const auto     pinned_options   = host_options.pinned_memory(true);
    GptModelInputs draft_input;
    draft_input.combo_tokens       = torch::tensor({11, 21, 22}, pinned_options);
    draft_input.input_lengths      = torch::tensor({1, 2}, host_options);
    draft_input.combo_position_ids = torch::tensor({5, 6, 7, 10, 11, 12, 11, 12, 13}, pinned_options);
    const auto tokens_alias        = draft_input.combo_tokens;
    const auto positions_alias     = draft_input.combo_position_ids;
    auto       sampled_tokens      = torch::tensor({{12}, {23}}, host_options);
    auto       next_positions      = torch::tensor({6, 7, 8, 12, 13, 14}, host_options);
    auto       hidden_states       = torch::arange(6, torch::kFloat32).reshape({3, 2}).cuda();
    TensorHolder holder;

    std::promise<void> started;
    auto               completed = std::async(std::launch::async, [&] {
        cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(stream));
        started.set_value();
        mtp::prepareDraftPrefillAfterTargetPrefill(
            draft_input, hidden_states, sampled_tokens, next_positions, 3, holder);
    });
    started.get_future().wait();
    EXPECT_EQ(completed.wait_for(std::chrono::seconds(1)), std::future_status::ready);

    gate.release();
    completed.get();
    stream.synchronize();
    EXPECT_FALSE(gate.timedOut());
    EXPECT_EQ(toVec<int32_t>(tokens_alias), (std::vector<int32_t>{11, 21, 22}));
    EXPECT_EQ(toVec<int32_t>(positions_alias), (std::vector<int32_t>{5, 6, 7, 10, 11, 12, 11, 12, 13}));
    EXPECT_EQ(toVec<int32_t>(draft_input.combo_tokens.cpu()), (std::vector<int32_t>{12, 22, 23}));
    EXPECT_EQ(toVec<int32_t>(draft_input.combo_position_ids),
              (std::vector<int32_t>{6, 7, 8, 11, 12, 13, 12, 13, 14}));
}
#endif

TEST_F(MtpComputeTest, SharedAdvanceReusesHiddenStates) {
    for (bool device_input : {false, true}) {
        const auto     device = device_input ? torch::kCUDA : torch::kCPU;
        GptModelInputs input;
        input.combo_tokens              = torch::tensor({1, 2}, torch::kInt32).to(device);
        input.sequence_lengths          = torch::tensor({8, 10}, torch::kInt32).to(device);
        input.combo_position_ids        = torch::tensor({7, 9}, torch::kInt32).to(device);
        auto         original_lengths   = input.sequence_lengths;
        auto         original_positions = input.combo_position_ids;
        auto         hidden_buffer      = torch::ones({2, 2}, torch::TensorOptions().device(torch::kCUDA));
        auto         draft_tokens       = torch::tensor({3, 4}, torch::kInt32).reshape({2, 1}).cuda();
        mtp::advanceDraftInput(input, hidden_buffer, draft_tokens);

        EXPECT_EQ(toVec<int32_t>(input.combo_tokens), (std::vector<int32_t>{3, 4}));
        EXPECT_EQ(toVec<int32_t>(input.sequence_lengths), (std::vector<int32_t>{9, 11}));
        EXPECT_EQ(toVec<int32_t>(input.combo_position_ids), (std::vector<int32_t>{8, 10}));
        EXPECT_EQ(input.sequence_lengths.device(), original_lengths.device());
        EXPECT_EQ(input.combo_position_ids.device(), original_positions.device());
        EXPECT_EQ(input.combo_position_ids.is_pinned(), !device_input);
        EXPECT_EQ(input.last_hidden_states.data_ptr(), hidden_buffer.data_ptr());
        EXPECT_TRUE(torch::equal(input.last_hidden_states, torch::ones_like(hidden_buffer)));
        EXPECT_EQ(toVec<int32_t>(original_lengths), (std::vector<int32_t>{8, 10}));
        EXPECT_EQ(toVec<int32_t>(original_positions), (std::vector<int32_t>{7, 9}));
    }
}

TEST_F(MtpComputeTest, SharedRejectionUsesExplicitSamplingParams) {
    speculative::SpeculativeSampler        sampler(torch::Tensor(), 2);
    speculative::SpeculativeSamplingParams params;
    params.do_sample    = torch::tensor({false, false}, torch::kBool);
    params.force_accept = torch::tensor({false, false}, torch::kBool);
    params.generators.resize(2);
    SamplerOutput draft;
    draft.token_ids = torch::tensor({{1, 2}, {1, 2}}, torch::kInt32).cuda();
    draft.all_probs = torch::zeros({2, 2, 4}, torch::TensorOptions().device(torch::kCUDA));
    draft.all_probs.scatter_(-1, draft.token_ids.to(torch::kLong).unsqueeze(-1), 1.0);
    SamplerOutput target;
    target.token_ids = torch::tensor({{1}, {2}, {3}, {3}, {2}, {0}}, torch::kInt32).cuda();
    target.all_probs = torch::zeros({2, 3, 4}, torch::TensorOptions().device(torch::kCUDA));
    target.all_probs.scatter_(-1, target.token_ids.to(torch::kLong).reshape({2, 3, 1}), 1.0);

    SpecLogitsVerifyRunner::LaunchResult verify_result;
    verify_result.processor_errors.resize(2);
    verify_result.processor_errors[1] = ErrorInfo(ErrorCode::INVALID_PARAMS, "speculative verification failed");
    speculative::SpeculativeSamplerOutput accepted;
    mtp::runRejectionSampling(sampler, params, draft, target, verify_result, accepted);
    ASSERT_TRUE(accepted.accept_tokens_cpu.defined());
    ASSERT_TRUE(accepted.accept_len_cpu.defined());
    accepted.transfer_done_event->synchronize();
    EXPECT_EQ(toVec<int32_t>(accepted.accept_len_cpu), (std::vector<int32_t>{3, 1}));
    EXPECT_EQ(toVec<int32_t>(accepted.accept_tokens_cpu[0]), (std::vector<int32_t>{1, 2, 3}));
    EXPECT_EQ(toVec<int32_t>(accepted.accept_len), (std::vector<int32_t>{3, 1}));
    EXPECT_EQ(toVec<int32_t>(accepted.accept_tokens[0]), (std::vector<int32_t>{1, 2, 3}));
    EXPECT_EQ(accepted.accept_tokens[1][0].item<int32_t>(), 3);
    ASSERT_EQ(accepted.processor_errors.size(), 2);
    EXPECT_FALSE(accepted.processor_errors[0].has_value());
    ASSERT_TRUE(accepted.processor_errors[1].has_value());
    EXPECT_EQ(accepted.processor_errors[1]->code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(accepted.processor_errors[1]->ToString(), "speculative verification failed");

    params.force_accept[1] = true;
    mtp::runRejectionSampling(sampler, params, draft, target, {}, accepted);
    accepted.transfer_done_event->synchronize();
    EXPECT_EQ(toVec<int32_t>(accepted.accept_len_cpu), (std::vector<int32_t>{3, 3}));
    EXPECT_EQ(toVec<int32_t>(accepted.accept_tokens_cpu[1]), (std::vector<int32_t>{1, 2, 0}));
    EXPECT_EQ(toVec<int32_t>(accepted.accept_len), (std::vector<int32_t>{3, 3}));
    EXPECT_EQ(toVec<int32_t>(accepted.accept_tokens[1]), (std::vector<int32_t>{1, 2, 0}));
    EXPECT_TRUE(accepted.processor_errors.empty());
}

TEST_F(MtpComputeTest, SharedRejectionAppliesCapBeforeCpuTransfer) {
    speculative::SpeculativeSampler        sampler(torch::Tensor(), 2);
    speculative::SpeculativeSamplingParams params;
    params.do_sample    = torch::tensor({false, false, false}, torch::kBool);
    params.force_accept = torch::tensor({true, false, false}, torch::kBool);
    params.generators.resize(3);
    SamplerOutput draft;
    draft.token_ids                = torch::tensor({{1, 2}, {4, 0}, {5, 6}}, torch::kInt32).cuda();
    draft.token_ids_are_point_mass = true;
    SamplerOutput target;
    target.token_ids =
        torch::tensor({{-1, 8}, {-1, 9}, {-1, 10}, {-1, 11}, {-1, 12}, {-1, 13}, {-1, 5}, {-1, 6}, {-1, 7}},
                      torch::kInt32)
            .cuda();
    target.all_probs = torch::zeros({3, 3, 17}, torch::TensorOptions().device(torch::kCUDA));
    target.all_probs.scatter_(-1, target.token_ids.select(1, 1).to(torch::kLong).reshape({3, 3, 1}), 1.0);

    for (bool device_cap : {false, true}) {
        SpecLogitsVerifyRunner::LaunchResult verify_result;
        verify_result.spec_cap_cpu = torch::tensor({1, 1, 2}, torch::kInt32);
        if (device_cap) {
            verify_result.spec_cap_gpu = verify_result.spec_cap_cpu.cuda();
            verify_result.spec_cap_cpu = torch::zeros_like(verify_result.spec_cap_cpu);
        }
        verify_result.processor_errors.resize(3);
        verify_result.processor_errors[1] = ErrorInfo(ErrorCode::INVALID_PARAMS, "speculative cap failed");
        speculative::SpeculativeSamplerOutput accepted;
        mtp::runRejectionSampling(sampler, params, draft, target, verify_result, accepted);

        ASSERT_TRUE(accepted.accept_tokens_cpu.defined());
        ASSERT_TRUE(accepted.accept_len_cpu.defined());
        EXPECT_TRUE(accepted.accept_tokens_cpu.device().is_cpu());
        EXPECT_TRUE(accepted.accept_len_cpu.device().is_cpu());
        EXPECT_TRUE(accepted.accept_tokens_cpu.is_contiguous());
        EXPECT_TRUE(accepted.accept_len_cpu.is_contiguous());
        accepted.transfer_done_event->synchronize();
        EXPECT_EQ(toVec<int32_t>(accepted.accept_len_cpu), (std::vector<int32_t>{2, 1, 3}));
        EXPECT_EQ(toVec<int32_t>(accepted.accept_tokens_cpu[0]), (std::vector<int32_t>{1, 9, 10}));
        EXPECT_EQ(accepted.accept_tokens_cpu[1][0].item<int32_t>(), 11);
        EXPECT_EQ(toVec<int32_t>(accepted.accept_tokens_cpu[2]), (std::vector<int32_t>{5, 6, 7}));
        EXPECT_TRUE(accepted.accept_tokens.is_cuda());
        EXPECT_TRUE(accepted.accept_len.is_cuda());
        EXPECT_EQ(toVec<int32_t>(accepted.accept_len), (std::vector<int32_t>{2, 1, 3}));
        EXPECT_EQ(toVec<int32_t>(accepted.accept_tokens[0]), (std::vector<int32_t>{1, 9, 10}));
        EXPECT_EQ(accepted.accept_tokens[1][0].item<int32_t>(), 11);
        EXPECT_EQ(toVec<int32_t>(accepted.accept_tokens[2]), (std::vector<int32_t>{5, 6, 7}));
        ASSERT_EQ(accepted.processor_errors.size(), 3);
        EXPECT_FALSE(accepted.processor_errors[0].has_value());
        ASSERT_TRUE(accepted.processor_errors[1].has_value());
        EXPECT_EQ(accepted.processor_errors[1]->code(), ErrorCode::INVALID_PARAMS);
        EXPECT_EQ(accepted.processor_errors[1]->ToString(), "speculative cap failed");
        EXPECT_FALSE(accepted.processor_errors[2].has_value());
    }
}

TEST_F(MtpComputeTest, DirectDecodeStep0GraphInputsFusedKernelEquivalence) {
    const auto cuda_i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);

    // Case 1: Shrinking batch (bs=3 into cap_bs=8) with dirty pre-existing tails,
    // factor=3 position ids, aligned BF16 hiddens (uint4 path), zero/negative seq clamp,
    // two FMHA+RoPE seq target pairs, and wide+narrow strided 2D block tables.
    constexpr int32_t bs       = 3;
    constexpr int32_t cap_bs   = 8;
    constexpr int32_t cg_n     = 8;
    constexpr int32_t pos_fac  = 3;
    constexpr int32_t hid_cols = 64;

    auto src_tokens    = torch::tensor({101, 202, 303}, cuda_i32);
    auto src_seq_lens  = torch::tensor({0, 17, 41}, cuda_i32);
    auto src_pos_ids   = torch::tensor({10, 11, 12, 20, 21, 22, 30, 31, 32}, cuda_i32);
    auto src_hiddens   = torch::arange(bs * hid_cols, cuda_bf16).reshape({bs, hid_cols});
    auto bt0_storage   = torch::arange(bs * 5, cuda_i32).reshape({bs, 5}) + 100;
    auto bt0_strided   = bt0_storage.narrow(1, 0, 4);  // stride(0)=5, cols=4
    auto bt1_src       = torch::arange(bs * 4, cuda_i32).reshape({bs, 4}) + 500;

    auto dst_input_ids = torch::full({cap_bs}, 999, cuda_i32);
    auto dst_pos_ids   = torch::full({cap_bs * pos_fac}, -77, cuda_i32);
    auto dst_seq_p1    = torch::full({cap_bs}, 888, cuda_i32);
    auto dst_fmha0     = torch::full({cg_n}, 777, cuda_i32);
    auto dst_fmha1     = torch::full({cg_n}, 666, cuda_i32);
    auto dst_rope0     = torch::full({cg_n}, 555, cuda_i32);
    auto dst_rope1     = torch::full({cg_n}, 444, cuda_i32);
    auto dst_hiddens   = torch::full({cap_bs, hid_cols}, 9.5f, cuda_bf16);
    auto dst_bt0       = torch::full({cap_bs, 6}, -99, cuda_i32);
    auto dst_bt1       = torch::full({cap_bs, 2}, -55, cuda_i32);

    mtp_device_kernels::DirectDecodeStep0GraphInputsParams params;
    params.batch_size         = bs;
    params.src_tokens         = src_tokens.data_ptr<int32_t>();
    params.dst_input_ids      = dst_input_ids.data_ptr<int32_t>();
    params.cap_input_ids      = cap_bs;
    params.src_seq_lens       = src_seq_lens.data_ptr<int32_t>();
    params.dst_seq_plus_1     = dst_seq_p1.data_ptr<int32_t>();
    params.cap_seq_plus_1     = cap_bs;
    params.src_pos_ids        = src_pos_ids.data_ptr<int32_t>();
    params.dst_pos_ids        = dst_pos_ids.data_ptr<int32_t>();
    params.live_pos_ids       = bs * pos_fac;
    params.cap_pos_ids        = cap_bs * pos_fac;
    params.src_hiddens        = src_hiddens.data_ptr();
    params.dst_hiddens        = dst_hiddens.data_ptr();
    params.live_hiddens_bytes = static_cast<int64_t>(src_hiddens.nbytes());
    params.cap_hiddens_bytes  = static_cast<int64_t>(dst_hiddens.nbytes());
    params.num_seq_targets    = 4;
    params.seq_targets[0]     = {dst_fmha0.data_ptr<int32_t>(), cg_n, 0};
    params.seq_targets[1]     = {dst_fmha1.data_ptr<int32_t>(), cg_n, 0};
    params.seq_targets[2]     = {dst_rope0.data_ptr<int32_t>(), cg_n, 1};
    params.seq_targets[3]     = {dst_rope1.data_ptr<int32_t>(), cg_n, 1};
    params.num_block_tables   = 2;
    params.block_tables[0] = {
        bt0_strided.data_ptr<int32_t>(), dst_bt0.data_ptr<int32_t>(), 4, static_cast<int32_t>(bt0_strided.stride(0)), cap_bs, 6};
    params.block_tables[1] = {
        bt1_src.data_ptr<int32_t>(), dst_bt1.data_ptr<int32_t>(), 2, static_cast<int32_t>(bt1_src.stride(0)), cap_bs, 2};

    mtp_device_kernels::invokeMtpPrepareDecodeStep0GraphInputs(params, src_tokens.device());
    at::cuda::getCurrentCUDAStream().synchronize();

    EXPECT_EQ(toVec<int32_t>(dst_input_ids), (std::vector<int32_t>{101, 202, 303, 0, 0, 0, 0, 0}));
    EXPECT_EQ(toVec<int32_t>(dst_seq_p1), (std::vector<int32_t>{1, 18, 42, 1, 1, 1, 1, 1}));
    EXPECT_EQ(toVec<int32_t>(dst_fmha0), (std::vector<int32_t>{1, 18, 42, 1, 1, 1, 1, 1}));
    EXPECT_EQ(toVec<int32_t>(dst_fmha1), (std::vector<int32_t>{1, 18, 42, 1, 1, 1, 1, 1}));
    EXPECT_EQ(toVec<int32_t>(dst_rope0), (std::vector<int32_t>{0, 17, 41, 0, 0, 0, 0, 0}));
    EXPECT_EQ(toVec<int32_t>(dst_rope1), (std::vector<int32_t>{0, 17, 41, 0, 0, 0, 0, 0}));

    std::vector<int32_t> expected_pos(cap_bs * pos_fac, 0);
    for (int i = 0; i < bs * pos_fac; ++i) {
        expected_pos[i] = src_pos_ids[i].item<int32_t>();
    }
    EXPECT_EQ(toVec<int32_t>(dst_pos_ids), expected_pos);

    auto expected_hiddens = torch::zeros({cap_bs, hid_cols}, cuda_bf16);
    expected_hiddens.narrow(0, 0, bs).copy_(src_hiddens);
    EXPECT_TRUE(torch::equal(dst_hiddens.cpu(), expected_hiddens.cpu()));

    auto expected_bt0 = torch::zeros({cap_bs, 6}, cuda_i32);
    expected_bt0.narrow(0, 0, bs).narrow(1, 0, 4).copy_(bt0_strided);
    EXPECT_TRUE(torch::equal(dst_bt0.cpu(), expected_bt0.cpu()));

    auto expected_bt1 = torch::zeros({cap_bs, 2}, cuda_i32);
    expected_bt1.narrow(0, 0, bs).copy_(bt1_src.narrow(1, 0, 2));
    EXPECT_TRUE(torch::equal(dst_bt1.cpu(), expected_bt1.cpu()));

    // Case 2: Unaligned row byte width (15 * 2 = 30 bytes/row -> non-uint4 fallback) + negative seq clamp.
    auto odd_src_tokens = torch::tensor({7, 9}, cuda_i32);
    auto odd_seq        = torch::tensor({-2, 5}, cuda_i32);
    auto odd_src_hid    = torch::arange(2 * 15, cuda_bf16).reshape({2, 15});
    auto odd_dst_ids    = torch::full({4}, -1, cuda_i32);
    auto odd_dst_sp1    = torch::full({4}, -1, cuda_i32);
    auto odd_dst_rope   = torch::full({4}, -1, cuda_i32);
    auto odd_dst_hid    = torch::full({4, 15}, 3.25f, cuda_bf16);

    mtp_device_kernels::DirectDecodeStep0GraphInputsParams odd_params;
    odd_params.batch_size         = 2;
    odd_params.src_tokens         = odd_src_tokens.data_ptr<int32_t>();
    odd_params.dst_input_ids      = odd_dst_ids.data_ptr<int32_t>();
    odd_params.cap_input_ids      = 4;
    odd_params.src_seq_lens       = odd_seq.data_ptr<int32_t>();
    odd_params.dst_seq_plus_1     = odd_dst_sp1.data_ptr<int32_t>();
    odd_params.cap_seq_plus_1     = 4;
    odd_params.src_hiddens        = odd_src_hid.data_ptr();
    odd_params.dst_hiddens        = odd_dst_hid.data_ptr();
    odd_params.live_hiddens_bytes = static_cast<int64_t>(odd_src_hid.nbytes());
    odd_params.cap_hiddens_bytes  = static_cast<int64_t>(odd_dst_hid.nbytes());
    odd_params.num_seq_targets    = 1;
    odd_params.seq_targets[0]     = {odd_dst_rope.data_ptr<int32_t>(), 4, 1};
    mtp_device_kernels::invokeMtpPrepareDecodeStep0GraphInputs(odd_params, odd_src_tokens.device());
    at::cuda::getCurrentCUDAStream().synchronize();

    EXPECT_EQ(toVec<int32_t>(odd_dst_ids), (std::vector<int32_t>{7, 9, 0, 0}));
    EXPECT_EQ(toVec<int32_t>(odd_dst_sp1), (std::vector<int32_t>{-1, 6, 1, 1}));
    EXPECT_EQ(toVec<int32_t>(odd_dst_rope), (std::vector<int32_t>{0, 5, 0, 0}));
    auto odd_expected_hid = torch::zeros({4, 15}, cuda_bf16);
    odd_expected_hid.narrow(0, 0, 2).copy_(odd_src_hid);
    EXPECT_TRUE(torch::equal(odd_dst_hid.cpu(), odd_expected_hid.cpu()));
}

TEST_F(MtpComputeTest, DirectMultiTokenGraphInputsFusedKernelEquivalence) {
    const auto cuda_i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);

    // Case 1: target_verify (is_draft_extend=0) with M-RoPE pos_factor=3, multi-tag block tables, and BF16 kv_offset.
    {
        constexpr int32_t bs       = 3;
        constexpr int32_t t_per_bs = 4;
        constexpr int32_t cap_bs   = 6;
        constexpr int32_t cap_tok  = cap_bs * t_per_bs;
        constexpr int32_t pos_fac  = 3;

        auto src_tokens  = torch::arange(100, 100 + bs * t_per_bs, cuda_i32);
        auto src_pfx     = torch::tensor({5, 11, 2}, cuda_i32);
        auto src_pos_ids = torch::arange(1, 1 + bs * t_per_bs * pos_fac, cuda_i32);

        auto bt_lin_wide = torch::tensor({{10, 11, 12, 99}, {20, 21, 22, 98}, {30, 31, 32, 97}}, cuda_i32);
        auto bt_lin_str  = bt_lin_wide.narrow(1, 0, 3);
        auto bt_full_src = torch::tensor({{7, 8}, {9, 10}, {11, 12}}, cuda_i32);

        auto dst_input_ids = torch::full({cap_tok}, -1, cuda_i32);
        auto dst_pos_ids   = torch::full({cap_tok * pos_fac}, -1, cuda_i32);
        auto dst_pfx       = torch::full({cap_bs}, -1, cuda_i32);
        auto dst_in        = torch::full({cap_bs}, -1, cuda_i32);
        auto dst_cu_seq    = torch::full({cap_bs + 1}, -1, cuda_i32);
        auto dst_cu_kv     = torch::full({cap_bs + 1}, -1, cuda_i32);
        auto dst_seq_p1    = torch::full({cap_bs}, -1, cuda_i32);
        auto dst_fmha_sl   = torch::full({cap_bs}, -1, cuda_i32);
        auto dst_bt_lin    = torch::full({cap_bs, 4}, -1, cuda_i32);
        auto dst_bt_full   = torch::full({cap_bs, 3}, -1, cuda_i32);
        auto dst_kv_offset = torch::full({cap_bs, 2, 3}, -1, cuda_i32);

        mtp_device_kernels::DirectMultiTokenGraphInputsParams params;
        params.batch_size            = bs;
        params.tokens_per_bs         = t_per_bs;
        params.cap_bs                = cap_bs;
        params.is_draft_extend       = 0;
        params.src_tokens            = src_tokens.data_ptr<int32_t>();
        params.dst_input_ids         = dst_input_ids.data_ptr<int32_t>();
        params.cap_input_ids         = cap_tok;
        params.src_pos_ids           = src_pos_ids.data_ptr<int32_t>();
        params.dst_pos_ids           = dst_pos_ids.data_ptr<int32_t>();
        params.live_pos_ids          = bs * t_per_bs * pos_fac;
        params.cap_pos_ids           = cap_tok * pos_fac;
        params.src_prefix_lengths    = src_pfx.data_ptr<int32_t>();
        params.dst_prefix_lengths    = dst_pfx.data_ptr<int32_t>();
        params.dst_input_lengths     = dst_in.data_ptr<int32_t>();
        params.dst_cu_seqlens        = dst_cu_seq.data_ptr<int32_t>();
        params.dst_cu_kv_seqlens     = dst_cu_kv.data_ptr<int32_t>();
        params.dst_seq_plus_1        = dst_seq_p1.data_ptr<int32_t>();
        params.num_seq_targets       = 1;
        params.seq_targets[0]        = {dst_fmha_sl.data_ptr<int32_t>(), cap_bs, 0};
        params.num_block_tables      = 2;
        params.block_tables[0]       = {bt_lin_str.data_ptr<int32_t>(),
                                        dst_bt_lin.data_ptr<int32_t>(),
                                        3,
                                        static_cast<int32_t>(bt_lin_str.stride(0)),
                                        cap_bs,
                                        4};
        params.block_tables[1]       = {bt_full_src.data_ptr<int32_t>(),
                                        dst_bt_full.data_ptr<int32_t>(),
                                        2,
                                        static_cast<int32_t>(bt_full_src.stride(0)),
                                        cap_bs,
                                        3};
        params.num_kv_offset_targets = 1;
        params.kv_offset_targets[0]  = {dst_kv_offset.data_ptr<int32_t>(), 1, cap_bs, 3};

        mtp_device_kernels::invokeMtpPrepareMultiTokenGraphInputs(params, src_tokens.device());
        at::cuda::getCurrentCUDAStream().synchronize();

        auto expected_ids = torch::zeros({cap_tok}, cuda_i32);
        expected_ids.narrow(0, 0, bs * t_per_bs).copy_(src_tokens);
        EXPECT_EQ(toVec<int32_t>(dst_input_ids), toVec<int32_t>(expected_ids));

        auto expected_pos = torch::zeros({cap_tok * pos_fac}, cuda_i32);
        expected_pos.narrow(0, 0, bs * t_per_bs * pos_fac).copy_(src_pos_ids);
        EXPECT_EQ(toVec<int32_t>(dst_pos_ids), toVec<int32_t>(expected_pos));

        EXPECT_EQ(toVec<int32_t>(dst_pfx), (std::vector<int32_t>{5, 11, 2, 0, 0, 0}));
        EXPECT_EQ(toVec<int32_t>(dst_in), (std::vector<int32_t>{4, 4, 4, 4, 4, 4}));
        EXPECT_EQ(toVec<int32_t>(dst_cu_seq), (std::vector<int32_t>{0, 4, 8, 12, 16, 20, 24}));
        EXPECT_EQ(toVec<int32_t>(dst_cu_kv), (std::vector<int32_t>{0, 9, 24, 30, 34, 38, 42}));
        EXPECT_EQ(toVec<int32_t>(dst_seq_p1), (std::vector<int32_t>{6, 12, 3, 4, 4, 4}));
        EXPECT_EQ(toVec<int32_t>(dst_fmha_sl), (std::vector<int32_t>{9, 15, 6, 4, 4, 4}));

        auto expected_bt_full = torch::zeros({cap_bs, 3}, cuda_i32);
        expected_bt_full.narrow(0, 0, bs).narrow(1, 0, 2).copy_(bt_full_src);
        EXPECT_TRUE(torch::equal(dst_bt_full.cpu(), expected_bt_full.cpu()));

        auto expected_kv_off = torch::stack({expected_bt_full * 2, expected_bt_full * 2 + 1}, /*dim=*/1);
        EXPECT_TRUE(torch::equal(dst_kv_offset.cpu(), expected_kv_off.cpu()));
    }

    // Case 2: is_draft_extend=1 (MTP_DRAFT_PREFILL) with hiddens, lm_output_indexes, and unaligned hiddens.
    {
        constexpr int32_t bs       = 3;
        constexpr int32_t t_per_bs = 3;
        constexpr int32_t cap_bs   = 6;
        constexpr int32_t cap_tok  = cap_bs * t_per_bs;
        constexpr int64_t hid_cols = 15;  // 30 bytes/row -> uint16/uint8 unaligned tail path

        auto src_tokens  = torch::arange(10, 10 + bs * t_per_bs, cuda_i32);
        auto src_pfx     = torch::tensor({3, 0, 7}, cuda_i32);
        auto src_lm_idx  = torch::tensor({1, 5, 6}, cuda_i32);
        auto src_hiddens = torch::arange(bs * t_per_bs * hid_cols, cuda_bf16).reshape({bs * t_per_bs, hid_cols});
        auto bt_src      = torch::tensor({{4, 5}, {6, 7}, {8, 9}}, cuda_i32);

        auto dst_input_ids = torch::full({cap_tok}, -1, cuda_i32);
        auto dst_hiddens   = torch::full({cap_tok, hid_cols}, 2.5f, cuda_bf16);
        auto dst_pfx       = torch::full({cap_bs}, -1, cuda_i32);
        auto dst_in        = torch::full({cap_bs}, -1, cuda_i32);
        auto dst_cu_seq    = torch::full({cap_bs + 1}, -1, cuda_i32);
        auto dst_cu_kv     = torch::full({cap_bs + 1}, -1, cuda_i32);
        auto dst_lm_idx    = torch::full({cap_bs}, -1, cuda_i32);
        auto dst_fmha_sl   = torch::full({cap_bs}, -1, cuda_i32);
        auto dst_bt        = torch::full({cap_bs, 3}, -1, cuda_i32);
        auto dst_kv_offset = torch::full({cap_bs, 2, 3}, -1, cuda_i32);

        mtp_device_kernels::DirectMultiTokenGraphInputsParams params;
        params.batch_size            = bs;
        params.tokens_per_bs         = t_per_bs;
        params.cap_bs                = cap_bs;
        params.is_draft_extend       = 1;
        params.src_tokens            = src_tokens.data_ptr<int32_t>();
        params.dst_input_ids         = dst_input_ids.data_ptr<int32_t>();
        params.cap_input_ids         = cap_tok;
        params.src_hiddens           = src_hiddens.data_ptr();
        params.dst_hiddens           = dst_hiddens.data_ptr();
        params.live_hiddens_bytes    = static_cast<int64_t>(src_hiddens.nbytes());
        params.cap_hiddens_bytes     = static_cast<int64_t>(dst_hiddens.nbytes());
        params.src_prefix_lengths    = src_pfx.data_ptr<int32_t>();
        params.dst_prefix_lengths    = dst_pfx.data_ptr<int32_t>();
        params.dst_input_lengths     = dst_in.data_ptr<int32_t>();
        params.dst_cu_seqlens        = dst_cu_seq.data_ptr<int32_t>();
        params.dst_cu_kv_seqlens     = dst_cu_kv.data_ptr<int32_t>();
        params.src_lm_output_indexes = src_lm_idx.data_ptr<int32_t>();
        params.dst_lm_output_indexes = dst_lm_idx.data_ptr<int32_t>();
        params.cap_lm_output_indexes = cap_bs;
        params.num_seq_targets       = 1;
        params.seq_targets[0]        = {dst_fmha_sl.data_ptr<int32_t>(), cap_bs, 0};
        params.num_block_tables      = 1;
        params.block_tables[0] = {bt_src.data_ptr<int32_t>(),
                                  dst_bt.data_ptr<int32_t>(),
                                  2,
                                  static_cast<int32_t>(bt_src.stride(0)),
                                  cap_bs,
                                  3};
        params.num_kv_offset_targets = 1;
        params.kv_offset_targets[0]  = {dst_kv_offset.data_ptr<int32_t>(), 0, cap_bs, 3};

        mtp_device_kernels::invokeMtpPrepareMultiTokenGraphInputs(params, src_tokens.device());
        at::cuda::getCurrentCUDAStream().synchronize();

        EXPECT_EQ(toVec<int32_t>(dst_pfx), (std::vector<int32_t>{3, 0, 7, 0, 0, 0}));
        EXPECT_EQ(toVec<int32_t>(dst_in), (std::vector<int32_t>{3, 3, 3, 0, 0, 0}));
        EXPECT_EQ(toVec<int32_t>(dst_cu_seq), (std::vector<int32_t>{0, 3, 6, 9, 9, 9, 9}));
        EXPECT_EQ(toVec<int32_t>(dst_cu_kv), (std::vector<int32_t>{0, 6, 9, 19, 19, 19, 19}));
        EXPECT_EQ(toVec<int32_t>(dst_lm_idx), (std::vector<int32_t>{1, 5, 6, 0, 0, 0}));
        EXPECT_EQ(toVec<int32_t>(dst_fmha_sl), (std::vector<int32_t>{6, 3, 10, 0, 0, 0}));

        auto expected_hid = torch::zeros({cap_tok, hid_cols}, cuda_bf16);
        expected_hid.narrow(0, 0, bs * t_per_bs).copy_(src_hiddens);
        EXPECT_TRUE(torch::equal(dst_hiddens.cpu(), expected_hid.cpu()));

        auto expected_bt = torch::zeros({cap_bs, 3}, cuda_i32);
        expected_bt.narrow(0, 0, bs).narrow(1, 0, 2).copy_(bt_src);
        EXPECT_TRUE(torch::equal(dst_bt.cpu(), expected_bt.cpu()));

        auto expected_kv_off = torch::stack({expected_bt * 2, expected_bt * 2 + 1}, /*dim=*/1);
        EXPECT_TRUE(torch::equal(dst_kv_offset.cpu(), expected_kv_off.cpu()));
    }

    // Case 3: Large bs > 256 chunked prefix sum for cu_kv_seqlens + explicit src_seq_plus_1.
    {
        constexpr int32_t bs       = 300;
        constexpr int32_t t_per_bs = 2;
        constexpr int32_t cap_bs   = 320;

        auto src_tokens = torch::arange(bs * t_per_bs, cuda_i32);
        auto src_pfx    = (torch::arange(bs, cuda_i32) % 7);
        auto src_seq_p1 = src_pfx + 10;
        auto bt_src     = torch::ones({bs, 2}, cuda_i32);

        auto dst_input_ids = torch::zeros({cap_bs * t_per_bs}, cuda_i32);
        auto dst_pfx       = torch::zeros({cap_bs}, cuda_i32);
        auto dst_in        = torch::zeros({cap_bs}, cuda_i32);
        auto dst_cu_seq    = torch::zeros({cap_bs + 1}, cuda_i32);
        auto dst_cu_kv     = torch::zeros({cap_bs + 1}, cuda_i32);
        auto dst_seq_p1    = torch::zeros({cap_bs}, cuda_i32);
        auto dst_bt        = torch::zeros({cap_bs, 2}, cuda_i32);

        mtp_device_kernels::DirectMultiTokenGraphInputsParams params;
        params.batch_size         = bs;
        params.tokens_per_bs      = t_per_bs;
        params.cap_bs             = cap_bs;
        params.is_draft_extend    = 0;
        params.src_tokens         = src_tokens.data_ptr<int32_t>();
        params.dst_input_ids      = dst_input_ids.data_ptr<int32_t>();
        params.cap_input_ids      = cap_bs * t_per_bs;
        params.src_prefix_lengths = src_pfx.data_ptr<int32_t>();
        params.src_seq_plus_1     = src_seq_p1.data_ptr<int32_t>();
        params.dst_prefix_lengths = dst_pfx.data_ptr<int32_t>();
        params.dst_input_lengths  = dst_in.data_ptr<int32_t>();
        params.dst_cu_seqlens     = dst_cu_seq.data_ptr<int32_t>();
        params.dst_cu_kv_seqlens  = dst_cu_kv.data_ptr<int32_t>();
        params.dst_seq_plus_1     = dst_seq_p1.data_ptr<int32_t>();
        params.num_block_tables   = 1;
        params.block_tables[0]    = {bt_src.data_ptr<int32_t>(), dst_bt.data_ptr<int32_t>(), 2, 2, cap_bs, 2};

        mtp_device_kernels::invokeMtpPrepareMultiTokenGraphInputs(params, src_tokens.device());
        at::cuda::getCurrentCUDAStream().synchronize();

        auto                 pfx_host = toVec<int32_t>(src_pfx);
        std::vector<int32_t> expected_cu_kv(cap_bs + 1, 0);
        for (int i = 0; i < bs; ++i) {
            expected_cu_kv[i + 1] = expected_cu_kv[i] + pfx_host[i] + t_per_bs;
        }
        for (int i = bs + 1; i <= cap_bs; ++i) {
            expected_cu_kv[i] = expected_cu_kv[bs] + (i - bs) * t_per_bs;
        }
        EXPECT_EQ(toVec<int32_t>(dst_cu_kv), expected_cu_kv);
        EXPECT_EQ(toVec<int32_t>(dst_seq_p1.narrow(0, 0, bs)), toVec<int32_t>(src_seq_p1));
        EXPECT_EQ(toVec<int32_t>(dst_seq_p1.narrow(0, bs, cap_bs - bs)), std::vector<int32_t>(cap_bs - bs, t_per_bs));
    }
}

TEST_F(MtpComputeTest, ResolveDraftTop1SamplerOutputUsesClonedTokenIdsAndFallsBackCleanly) {
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    auto logits = torch::tensor({{0.1f, 0.2f, 5.0f, 0.3f, 0.4f},
                                 {0.1f, 0.2f, 0.3f, 0.4f, 6.0f},
                                 {0.1f, 7.0f, 0.3f, 0.4f, 0.5f}},
                                cuda_f32);
    speculative::FastTopKSampler fallback_with_probs(torch::Tensor(), /*materialize_all_probs=*/true);
    speculative::FastTopKSampler fallback_point_mass(torch::Tensor(), /*materialize_all_probs=*/false);
    const auto                   ref = fallback_point_mass.forward(logits, 1);

    // Non-contiguous [3, 1] CUDA int32 token_ids simulates borrowed dist_argmax buffer views.
    auto            backing = torch::tensor({{9, 2}, {9, 4}, {9, 1}}, cuda_i32);
    GptModelOutputs out_dist;
    out_dist.logits    = logits;
    out_dist.token_ids = backing.narrow(1, 1, 1);
    ASSERT_FALSE(out_dist.token_ids.is_contiguous());

    const auto sampled = mtp::resolveDraftTop1SamplerOutput(
        out_dist, torch::Tensor(), fallback_with_probs, /*use_distributed_argmax=*/true, /*expected_rows=*/3);
    EXPECT_TRUE(sampled.token_ids_are_point_mass);
    EXPECT_FALSE(sampled.all_probs.defined());
    EXPECT_TRUE(sampled.token_ids.is_cuda());
    EXPECT_TRUE(sampled.token_ids.is_contiguous());
    EXPECT_EQ(sampled.token_ids.scalar_type(), torch::kInt32);
    EXPECT_EQ(sampled.token_ids.sizes(), (torch::IntArrayRef{3, 1}));
    EXPECT_TRUE(torch::equal(sampled.token_ids.cpu(), ref.token_ids.cpu()));

    // Mutating the source buffer must not affect the cloned sampler output.
    backing.fill_(0);
    EXPECT_EQ(toVec<int32_t>(sampled.token_ids), (std::vector<int32_t>{2, 4, 1}));

    // Empty [0, 1] CUDA int32 token_ids succeeds without triggering fallback.
    GptModelOutputs out_empty;
    out_empty.token_ids = torch::empty({0, 1}, cuda_i32);
    const auto sampled_empty = mtp::resolveDraftTop1SamplerOutput(
        out_empty, torch::Tensor(), fallback_with_probs, /*use_distributed_argmax=*/true, /*expected_rows=*/0);
    EXPECT_TRUE(sampled_empty.token_ids_are_point_mass);
    EXPECT_EQ(sampled_empty.token_ids.sizes(), (torch::IntArrayRef{0, 1}));

    // Any opt-out flag or contract mismatch must cleanly fall back to FastTopKSampler.
    auto assert_fallback = [&](const torch::Tensor& bad_token_ids, bool use_dist_argmax, int64_t expected_rows) {
        GptModelOutputs out;
        out.logits    = logits;
        out.token_ids = bad_token_ids;
        const auto res = mtp::resolveDraftTop1SamplerOutput(
            out, torch::Tensor(), fallback_with_probs, use_dist_argmax, expected_rows);
        EXPECT_FALSE(res.token_ids_are_point_mass);
        EXPECT_TRUE(res.all_probs.defined());
        EXPECT_EQ(toVec<int32_t>(res.token_ids), (std::vector<int32_t>{2, 4, 1}));
    };

    const auto good_ids = torch::tensor({{2}, {4}, {1}}, cuda_i32);
    assert_fallback(good_ids, /*use_dist_argmax=*/false, 3);
    assert_fallback(torch::Tensor(), /*use_dist_argmax=*/true, 3);
    assert_fallback(good_ids.cpu(), /*use_dist_argmax=*/true, 3);
    assert_fallback(torch::tensor({2, 4, 1}, cuda_i32), /*use_dist_argmax=*/true, 3);
    assert_fallback(good_ids.to(torch::kInt64), /*use_dist_argmax=*/true, 3);
    assert_fallback(torch::zeros({3, 2}, cuda_i32), /*use_dist_argmax=*/true, 3);
    assert_fallback(good_ids, /*use_dist_argmax=*/true, /*expected_rows=*/2);
}

TEST_F(MtpComputeTest, SyncDraftPrefillAfterVerifySingleRankIsNoOp) {
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    ParallelismConfig pcfg;
    pcfg.tp_size = 1;
    pcfg.tp_rank = 0;

    for (bool opt : {false, true}) {
        for (auto layout : {mtp::DraftInputLayout::FIXED_WIDTH, mtp::DraftInputLayout::COMPACT}) {
            GptModelInputs input;
            input.combo_tokens       = torch::tensor({10, 11, 12, 13}, cuda_i32);
            input.lm_output_indexes  = torch::tensor({1, 3}, cuda_i32);
            input.last_hidden_states = torch::arange(8, cuda_f32).reshape({4, 2});

            mtp::PostRejectionSyncOptions opts;
            opts.optimize_broadcasts = opt;
            opts.verify_width        = 2;
            opts.accept_len          = torch::tensor({2, 2}, cuda_i32);
            opts.accept_len_synced   = opt;

            mtp::syncDraftPrefillAfterVerify(input, layout, pcfg, opts);
            EXPECT_EQ(toVec<int32_t>(input.combo_tokens), (std::vector<int32_t>{10, 11, 12, 13}));
            EXPECT_EQ(toVec<int32_t>(input.lm_output_indexes), (std::vector<int32_t>{1, 3}));
        }
    }
}

}  // namespace rtp_llm
