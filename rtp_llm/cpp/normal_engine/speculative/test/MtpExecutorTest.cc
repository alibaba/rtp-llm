#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <tuple>
#include <spawn.h>
#include <sys/wait.h>
#include <pybind11/embed.h>
#include <torch/extension.h>
#include <unistd.h>
#include <utility>
#include "torch/all.h"
#include "gtest/gtest.h"
#include "rtp_llm/cpp/distribute/CpuTpBroadcaster.h"
#include "kmonitor/client/core/MetricsRecord.h"

extern char** environ;

// The ROCm compiler wrapper drops -fno-access-control. These existing
// executor policy fixtures intentionally inspect protected engine/stream state.
#define protected public
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/TestLayoutSpec.h"
#include "rtp_llm/cpp/observability/ExecutionRecorder.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "alog/Configurator.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"
#include "rtp_llm/cpp/models/context_parallel/ZigzagProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/models/SamplingRows.h"
#include "rtp_llm/cpp/normal_engine/HiddenStateCapturePolicy.h"
#include "autil/EnvUtil.h"

#define private public
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/models/SampleInfos.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/normal_engine/test/MockEngine.h"
#undef protected
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#include <ATen/cuda/CUDAContext.h>
#endif

namespace rtp_llm {

void registerExecCtxOps(pybind11::module& m);

using namespace std;
namespace spec = speculative;

#if USING_CUDA
TEST(TensorHolderAsyncTest, PinnedCopiesSurviveReleaseWithoutWaitingForGpu) {
    const auto        stream = at::cuda::getStreamFromPool();
    const auto        pinned = torch::TensorOptions(torch::kInt32).pinned_memory(true);
    auto              source = torch::full({65536}, 73, pinned);
    auto              output = torch::empty({65536}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
    std::atomic<bool> ready{false};
    std::thread       unblock([&ready] {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        ready.store(true, std::memory_order_release);
    });
    auto              join = std::shared_ptr<void>(nullptr, [&unblock, &ready](void*) {
        ready.store(true, std::memory_order_release);
        unblock.join();
    });
    C10_CUDA_CHECK(cudaLaunchHostFunc(
        stream.stream(),
        [](void* context) {
            auto* ready = static_cast<std::atomic<bool>*>(context);
            while (!ready->load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        },
        &ready));
    C10_CUDA_CHECK(cudaMemcpyAsync(
        output.data_ptr(), source.data_ptr(), source.nbytes(), cudaMemcpyHostToDevice, stream.stream()));
    TensorHolder holder;
    holder.hold_host(source);
    source = torch::Tensor();
    // Retire an older phase too: switching from count-based to stream-owned
    // retention must protect every outstanding pinned allocation.
    holder.release();
    holder.release(stream);
    EXPECT_TRUE(holder.clear_tensors.empty());
    EXPECT_TRUE(holder.tensors.empty());
    EXPECT_EQ(cudaErrorNotReady, cudaStreamQuery(stream.stream()));
    auto overwrite = torch::zeros({65536}, pinned);
    ready.store(true, std::memory_order_release);
    stream.synchronize();
    EXPECT_TRUE(torch::equal(output.cpu(), torch::full({65536}, 73, torch::kInt32)));
}

TEST(TensorHolderAsyncTest, ExternalHostOwnershipFollowsConsumerEvent) {
    for (bool destroy_while_pending : {false, true}) {
        const auto stream       = at::cuda::getStreamFromPool();
        const auto other_stream = at::cuda::getStreamFromPool();
        void*      allocation   = nullptr;
        C10_CUDA_CHECK(cudaHostAlloc(&allocation, 65536 * sizeof(int32_t), cudaHostAllocDefault));
        auto              memory = std::shared_ptr<void>(allocation, [](void* p) { cudaFreeHost(p); });
        std::atomic<bool> released{false};
        auto              source = torch::from_blob(
            allocation,
            {65536},
            [&released](void*) { released.store(true, std::memory_order_release); },
            torch::kInt32);
        source.fill_(91);
        auto              output = torch::empty({65536}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
        std::atomic<bool> ready{false};
        std::thread       unblock([&ready] {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            ready.store(true, std::memory_order_release);
        });
        auto              join = std::shared_ptr<void>(nullptr, [&unblock, &ready](void*) {
            ready.store(true, std::memory_order_release);
            unblock.join();
        });
        C10_CUDA_CHECK(cudaLaunchHostFunc(
            stream.stream(),
            [](void* context) {
                auto* gate = static_cast<std::atomic<bool>*>(context);
                while (!gate->load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            },
            &ready));
        C10_CUDA_CHECK(cudaMemcpyAsync(
            output.data_ptr(), source.data_ptr(), source.nbytes(), cudaMemcpyHostToDevice, stream.stream()));
        auto holder = std::make_unique<TensorHolder>();
        holder->hold_host(source);
        source = torch::Tensor();
        holder->release();
        holder->release(stream);
        EXPECT_EQ(cudaErrorNotReady, cudaStreamQuery(stream.stream()));
        EXPECT_FALSE(released.load(std::memory_order_acquire));
        // A later release on an idle stream must not retire this allocation.
        holder->release(other_stream);
        EXPECT_FALSE(released.load(std::memory_order_acquire));
        if (destroy_while_pending) {
            holder.reset();
            EXPECT_EQ(cudaSuccess, cudaStreamQuery(stream.stream()));
        } else {
            ready.store(true, std::memory_order_release);
            stream.synchronize();
            holder->release();
        }
        EXPECT_TRUE(released.load(std::memory_order_acquire));
        EXPECT_TRUE(torch::equal(output.cpu(), torch::full({65536}, 91, torch::kInt32)));
    }
}

namespace {

// Hold only a CUDA stream's completion event, without an SM spin kernel. The
// watchdog bounds a regression that calls synchronize() instead of query().
class ScopedMetricsStreamGate {
public:
    explicit ScopedMetricsStreamGate(cuda_graph::GraphStream stream): state_(std::make_shared<State>()) {
        auto*      callback_state = new std::shared_ptr<State>(state_);
        const auto status         = cudaLaunchHostFunc(
            stream.stream(),
            [](void* opaque) {
                std::unique_ptr<std::shared_ptr<State>> owner(static_cast<std::shared_ptr<State>*>(opaque));
                auto&                                   state = **owner;
                std::unique_lock<std::mutex>            lock(state.mutex);
                if (!state.cv.wait_for(lock, std::chrono::seconds(5), [&] { return state.released; })) {
                    state.timed_out.store(true);
                }
            },
            callback_state);
        if (status != cudaSuccess) {
            delete callback_state;
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    ~ScopedMetricsStreamGate() {
        release();
    }

    void release() {
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->released = true;
        }
        state_->cv.notify_all();
    }

    bool timedOut() const {
        return state_->timed_out.load();
    }

private:
    struct State {
        std::mutex              mutex;
        std::condition_variable cv;
        bool                    released = false;
        std::atomic<bool>       timed_out{false};
    };
    std::shared_ptr<State> state_;
};

}  // namespace
#endif

TEST(MtpExecutorPolicyTest, DraftInitKeepsEplbDisabled) {
    py::scoped_interpreter interpreter;
    EngineInitParams       base_params;
    py::dict               py_model;
    base_params.eplb_config.eplb_mode                    = EplbMode::ALL;
    base_params.eplb_config.redundant_expert             = 32;
    base_params.eplb_config.eplb_metrics_report_interval = 4;
    ModelConfig                  draft_model_config;
    ProposeModelEngineInitParams params(1, SP_TYPE_VANILLA, 3, draft_model_config, base_params, Weights{}, py_model);

    const auto& draft = params.getEngineInitParams();
    EXPECT_TRUE(draft.py_model.is(py_model));
    EXPECT_TRUE(draft.weight_manager.is_none());
    EXPECT_EQ(draft.eplb_config.eplb_mode, EplbMode::NONE);
    EXPECT_EQ(draft.eplb_config.redundant_expert, 0);
    EXPECT_EQ(draft.eplb_config.eplb_metrics_report_interval, 0);
    EXPECT_EQ(base_params.eplb_config.eplb_mode, EplbMode::ALL);
    EXPECT_EQ(base_params.eplb_config.redundant_expert, 32);
    EXPECT_EQ(base_params.eplb_config.eplb_metrics_report_interval, 4);
}
TEST(MtpExecutorPolicyTest, SpeculativePrefillCPRequiresPrefillRole) {
    PrefillCPConfig prefill_cp_config;
    prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    EXPECT_TRUE(MtpExecutor::speculativePrefillCPRoleIsValid(prefill_cp_config, RoleType::PREFILL));

    PrefillCPConfig decode_cp_config;
    decode_cp_config.method = CPRotateMethod::PREFILL_CP;
    EXPECT_FALSE(decode_cp_config.is_enabled());
    EXPECT_TRUE(MtpExecutor::speculativePrefillCPRoleIsValid(decode_cp_config, RoleType::DECODE));

    // A split-enabled decode/colocated engine would conflate the two roles:
    // its proposal block would be fed through the prefill CP splitter.
    decode_cp_config.method = CPRotateMethod::ALL_GATHER;
    EXPECT_FALSE(MtpExecutor::speculativePrefillCPRoleIsValid(decode_cp_config, RoleType::DECODE));
    EXPECT_FALSE(MtpExecutor::speculativePrefillCPRoleIsValid(decode_cp_config, RoleType::PDFUSION));
}

TEST(MtpExecutorPolicyTest, DSparkPrefillRoleDisablesDraftGraphCapture) {
    // A DSpARK PREFILL worker only seeds the draft feature KV and never runs
    // the fixed-width decode proposal/commit; capturing those graphs there
    // wastes graph-pool memory and can OOM CP-RR startup.
    EXPECT_FALSE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/true, RoleType::PREFILL));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/true, RoleType::DECODE));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/true, RoleType::PDFUSION));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/false, RoleType::PREFILL));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/false, RoleType::DECODE));
}

TEST(MtpExecutorPolicyTest, MtpInputHiddenSizeDerivesCheckedHyperConnectionWidth) {
    ModelConfig config;
    config.hidden_size = 8;
    config.hc_mult     = 4;
    EXPECT_EQ(config.getMtpInputHiddenSize(), 32);

    config.hidden_size = 0;
    EXPECT_THROW(config.getMtpInputHiddenSize(), std::runtime_error);
    config.hidden_size = 8;
    config.hc_mult     = 0;
    EXPECT_THROW(config.getMtpInputHiddenSize(), std::runtime_error);
    config.hc_mult = std::numeric_limits<int64_t>::max();
    EXPECT_THROW(config.getMtpInputHiddenSize(), std::runtime_error);
}

TEST(MtpExecutorPolicyTest, CpRestoreSnapshotOwnsMutableHostInput) {
    auto         input_lengths = torch::tensor({3683}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
    TensorHolder holder;
    auto         snapshot = MtpExecutor::snapshotMutableHostInput(input_lengths, holder);

    ASSERT_FALSE(snapshot.is_cuda());
    ASSERT_TRUE(snapshot.is_pinned());
    ASSERT_EQ(holder.tensors.size(), 1);
    ASSERT_TRUE(holder.tensors.front().is_pinned());
    ASSERT_NE(holder.tensors.front().data_ptr(), input_lengths.data_ptr());
    input_lengths.fill_(922);
    EXPECT_EQ(holder.tensors.front().item<int32_t>(), 3683);
    EXPECT_EQ(snapshot.item<int32_t>(), 3683);

    auto device_input    = input_lengths.to(torch::kCUDA);
    auto device_snapshot = MtpExecutor::snapshotMutableHostInput(device_input, holder);
    EXPECT_EQ(device_snapshot.data_ptr(), device_input.data_ptr());
    EXPECT_EQ(holder.tensors.size(), 1);
}

TEST(MtpExecutorPolicyTest, HybridCacheWaitsBeforeReadingNextRoundHostState) {
    EXPECT_FALSE(MtpExecutor::mustWaitBeforeStreamPreparation(
        /*stream_async=*/false, /*drop_broad_sync=*/false, /*linear_attention=*/true));
    EXPECT_TRUE(MtpExecutor::mustWaitBeforeStreamPreparation(
        /*stream_async=*/true, /*drop_broad_sync=*/false, /*linear_attention=*/false));
    EXPECT_FALSE(MtpExecutor::mustWaitBeforeStreamPreparation(
        /*stream_async=*/true, /*drop_broad_sync=*/true, /*linear_attention=*/false));
    EXPECT_TRUE(MtpExecutor::mustWaitBeforeStreamPreparation(
        /*stream_async=*/true, /*drop_broad_sync=*/true, /*linear_attention=*/true));
    EXPECT_FALSE(MtpExecutor::mustWaitBeforeStreamPreparation(/*stream_async=*/true,
                                                              /*drop_broad_sync=*/true,
                                                              /*linear_attention=*/true,
                                                              /*cache_snapshot_ready=*/true));
}

TEST(MtpExecutorPolicyTest, MtpSequenceUpperBoundChainsUntilBookkeepingCatchesUp) {
    constexpr int width      = 8;
    const int     first_next = MtpExecutor::selectMtpPreviousSeqLenUpperBound(
                               /*pending=*/false, /*previous_next_bound=*/-1, /*host_seq_len=*/96)
                           + width;
    const int second_next = MtpExecutor::selectMtpPreviousSeqLenUpperBound(
                                /*pending=*/true, /*previous_next_bound=*/first_next, /*host_seq_len=*/96)
                            + width;
    const int third_next = MtpExecutor::selectMtpPreviousSeqLenUpperBound(
                               /*pending=*/true, /*previous_next_bound=*/second_next, /*host_seq_len=*/96)
                           + width;
    EXPECT_EQ(104, first_next);
    EXPECT_EQ(112, second_next);
    EXPECT_EQ(120, third_next);
    EXPECT_EQ(96,
              MtpExecutor::selectMtpPreviousSeqLenUpperBound(
                  /*pending=*/false, /*previous_next_bound=*/third_next, /*host_seq_len=*/96));
    EXPECT_EQ(96,
              MtpExecutor::selectMtpPreviousSeqLenUpperBound(
                  /*pending=*/true, /*previous_next_bound=*/-1, /*host_seq_len=*/96));
}

TEST(MtpExecutorPolicyTest, V41DecodeReservationKeepsGenericAndPrefillPolicies) {
    EXPECT_TRUE(MtpExecutor::v41AsyncCacheReservationAllowed("deepseek_v41", RoleType::DECODE, 1, false));
    EXPECT_FALSE(MtpExecutor::v41AsyncCacheReservationAllowed("deepseek_v41", RoleType::PREFILL, 1, false));
    EXPECT_FALSE(MtpExecutor::v41AsyncCacheReservationAllowed("deepseek_v41", RoleType::DECODE, 4, false));
    EXPECT_FALSE(MtpExecutor::v41AsyncCacheReservationAllowed("deepseek_v41", RoleType::DECODE, 1, true));
    EXPECT_FALSE(MtpExecutor::v41AsyncCacheReservationAllowed("deepseek_v4", RoleType::DECODE, 1, false));

    auto transfer = std::make_shared<torch::Event>(torch::kCUDA);
    auto commit   = std::make_shared<torch::Event>(torch::kCUDA);
    EXPECT_EQ(MtpExecutor::bookkeepingReadyEvent(true, transfer, commit), commit);
    EXPECT_EQ(MtpExecutor::bookkeepingReadyEvent(false, transfer, commit), transfer);
    EXPECT_EQ(MtpExecutor::bookkeepingReadyEvent(false, transfer, nullptr), transfer);
    EXPECT_ANY_THROW(MtpExecutor::bookkeepingReadyEvent(true, transfer, nullptr));
}

TEST(MtpExecutorPolicyTest, DSparkPositionStateAdvancesByAcceptedLength) {
    auto verify_positions = torch::tensor(
        {10, 20, 30, 11, 21, 31, 12, 22, 32, 13, 23, 33, 100, 200, 300, 101, 201, 301, 102, 202, 302, 103, 203, 303},
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto accept_len = torch::tensor({2, 4}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto next_positions =
        MtpExecutor::advanceVerifyPositionIds(verify_positions, accept_len, /*batch_size=*/2, /*verify_width=*/4);

    EXPECT_TRUE(
        torch::equal(next_positions.reshape({-1}).cpu(), torch::tensor({12, 22, 32, 104, 204, 304}, torch::kInt32)));
    EXPECT_TRUE(next_positions.is_cuda());
}

TEST(MtpExecutorPolicyTest, TorchSpecDSparkGammaFiveAndSevenAdvanceEveryAcceptedLength) {
    for (const int32_t gamma : {5, 7}) {
        SCOPED_TRACE(gamma);
        constexpr int64_t batch_size       = 2;
        constexpr int64_t position_factor  = 3;
        const int64_t     verify_width     = gamma + 1;
        auto              verify_positions = torch::arange(0,
                                              batch_size * verify_width * position_factor,
                                              torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        for (int32_t accepted_draft = 0; accepted_draft <= gamma; ++accepted_draft) {
            // accept_len includes the bonus/replacement target token, hence
            // every accepted_draft count advances by one through gamma + 1.
            auto accept_len = torch::tensor({accepted_draft + 1, gamma - accepted_draft + 1},
                                            torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
            auto next = MtpExecutor::advanceVerifyPositionIds(verify_positions, accept_len, batch_size, verify_width);
            auto expected = torch::tensor(
                std::vector<int32_t>{accepted_draft + 1,
                                     accepted_draft + 2,
                                     accepted_draft + 3,
                                     static_cast<int32_t>(verify_width * position_factor + gamma - accepted_draft + 1),
                                     static_cast<int32_t>(verify_width * position_factor + gamma - accepted_draft + 2),
                                     static_cast<int32_t>(verify_width * position_factor + gamma - accepted_draft + 3)},
                torch::kInt32);
            EXPECT_TRUE(torch::equal(next.reshape({-1}).cpu(), expected));
            EXPECT_TRUE(next.is_cuda());
        }
    }
}

struct MtpExecutorTestConfig {
    size_t  max_seq_len            = 2048;
    size_t  vocab_size             = 4;
    size_t  num_layers             = 1;
    size_t  gen_num_per_cycle      = 4;
    size_t  vocab_size_override    = 0;  // 0 means use vocab_size
    int64_t mm_position_ids_style  = 0;
    int     position_id_len_factor = 1;
    int     tp_size                = 1;
    bool    enable_hidden_state_capture = false;

    SpeculativeType sp_type                   = SP_TYPE_MTP;
    int64_t         dspark_mask_token_id      = -1;
    RoleType        role_type                 = RoleType::PDFUSION;
    bool            enable_batch_record       = false;
    double          record_decode_sample_rate = 1.0;
};

template<typename T>
struct TestDataHolder {
    queue<T> test_data;

    T get() {
        if (test_data.empty()) {
            throw std::runtime_error("[test] Test data is empty");
        }

        T res = test_data.front();
        test_data.pop();
        return res;
    }

    void push(const T& res) {
        test_data.push(res);
    }

    void push(const vector<T>& res) {
        for (const auto& r : res) {
            test_data.push(r);
        }
    }
};

template<typename T>
vector<T> createRandomVector(size_t size, int max_val) {
    std::random_device                rd;
    std::mt19937                      gen(rd());
    std::uniform_real_distribution<T> dis(0.0, max_val);
    vector<T>                         vec(size);
    for (size_t i = 0; i < size; i++) {
        vec[i] = dis(gen);
    }
    return vec;
}

// for int type, use uniform_int_distribution
vector<int> createRandomVector(size_t size, int max_val) {
    std::random_device                 rd;
    std::mt19937                       gen(rd());
    std::uniform_int_distribution<int> dis(0, max_val);
    vector<int>                        vec(size);
    for (size_t i = 0; i < size; i++) {
        vec[i] = dis(gen);
    }
    return vec;
}

void checkTensorEqual(const torch::Tensor& t1, const torch::Tensor& t2) {
    bool t1_empty = !t1.defined() || t1.numel() == 0;
    bool t2_empty = !t2.defined() || t2.numel() == 0;
    if (t1_empty && t2_empty)
        return;
    if (t1_empty || t2_empty) {
        string t1_info = t1_empty ? "t1 is empty" : "t1 size: " + to_string(t1.numel());
        string t2_info = t2_empty ? "t2 is empty" : "t2 size: " + to_string(t2.numel());
        throw std::runtime_error("[test] Tensor mismatch: " + t1_info + " " + t2_info);
    }
    auto a = t1.cpu().contiguous();
    auto b = t2.cpu().contiguous();
    EXPECT_TRUE(torch::equal(a, b)) << "Tensors are not equal:\n" << a << "\nvs\n" << b;
}

template<typename T>
vector<T> toVec(const torch::Tensor& t) {
    auto c = t.cpu().contiguous();
    return vector<T>(c.data_ptr<T>(), c.data_ptr<T>() + c.numel());
}

template<typename T>
vector<T> catVectors(const vector<vector<T>>& vectors) {
    vector<T> result;
    for (const auto& vec : vectors) {
        result.insert(result.end(), vec.begin(), vec.end());
    }
    return result;
}

class FakeModel: public ModelBase {
public:
    FakeModel() = default;
    std::function<void(GptModelInputs&)> forward_hook;

    FakeModel(const GptModelInitParams& params) {
        weights_  = params.weights;
        model_id_ = params.model_id;
    }

    HiddenStateCaptureAdmissionResult tryReserveHiddenStateCapture(int64_t request_id, int64_t valid_tokens) override {
        capture_reservation_attempts_.emplace_back(request_id, valid_tokens);
        if (!capture_admission_) {
            return {ErrorCode::HIDDEN_STATE_CAPTURE_BACKPRESSURE, "test capture quota occupied"};
        }
        return std::exchange(capture_admission_, {});
    }

    void setCaptureAdmission(HiddenStateCaptureReservationPtr reservation) {
        capture_admission_ = std::move(reservation);
    }

    std::vector<std::pair<int64_t, int64_t>> captureReservationAttempts() const {
        return capture_reservation_attempts_;
    }

    std::vector<std::pair<int64_t, int64_t>> capturedRequests() const {
        return captured_requests_;
    }

    GptModelOutputs forward(const GptModelInputs& inputs) override {
        if (!skip_input_check_) {
            checkInputs(inputs);
        }
        if (inputs.capture_hidden_states) {
            // Record the target routing before CP mutates metadata. Admission,
            // submitted protection and quota belong to the real publisher tests.
            const auto ids     = inputs.request_id.cpu().contiguous();
            const auto lengths = inputs.input_lengths.cpu().contiguous();
            EXPECT_EQ(ids.numel(), lengths.numel());
            for (int64_t i = 0; i < ids.numel() && i < lengths.numel(); ++i) {
                captured_requests_.emplace_back(ids.data_ptr<int64_t>()[i], lengths.data_ptr<int32_t>()[i]);
            }
        }
        if (!expected_target_verify_.empty()) {
            EXPECT_EQ(inputs.is_target_verify, expected_target_verify_.front());
            expected_target_verify_.pop();
        }
        if (forward_trace_ != nullptr) {
            forward_trace_->push_back(forward_trace_label_);
        }
        if (post_forward_combo_tokens_.defined()) {
            auto& mutable_inputs        = const_cast<GptModelInputs&>(inputs);
            mutable_inputs.combo_tokens = post_forward_combo_tokens_;
            mutable_inputs.input_lengths.copy_(post_forward_input_lengths_);
        }
        if (forward_hook) {
            forward_hook(const_cast<GptModelInputs&>(inputs));
        }
        ++forward_count_;
        recordEvent("forward");
        if (forward_observer_) {
            forward_observer_();
        }
        return output_holder.get();
    }

    void loadMtpIndexerTopk(const torch::Tensor& topk) override {
        loaded_indexer_seed_ = topk.clone();
    }

    torch::Tensor snapshotMtpIndexerTopk(int64_t batch_size) override {
        return indexer_snapshot_.narrow(0, 0, batch_size);
    }

    torch::Tensor loaded_indexer_seed_;
    torch::Tensor indexer_snapshot_;

    size_t forwardCount() const {
        return forward_count_;
    }

    std::string waitCacheStorePublication() override {
        recordEvent("wait_publication");
        if (publication_observer_) {
            publication_observer_();
        }
        if (publication_exception_) {
            std::rethrow_exception(publication_exception_);
        }
        return publication_error_;
    }

    std::function<std::optional<bool>(bool)> host_status_reducer;
    std::optional<bool>                      reduceSpeculativeTargetPrepareStatus(bool local_ok) override {
        return host_status_reducer ? host_status_reducer(local_ok) : std::nullopt;
    }

    bool hasSpeculativeTargetCommitHooks() const override {
        return speculative_target_commit_enabled_;
    }

    bool supportsAsyncSpeculativeTargetVerdict() const override {
        return async_speculative_target_verdict_enabled_;
    }

    bool supportsFastGreedyMtpSampling() const override {
        return fast_greedy_mtp_sampling_enabled_;
    }

    void setSupportsFastGreedyMtpSampling(bool enabled) {
        fast_greedy_mtp_sampling_enabled_ = enabled;
    }

    std::string prepareSpeculativeTargetCommit(const torch::Tensor& accept_len) override {
        return prepareSpeculativeTargetCommit(accept_len, false);
    }

    std::string prepareSpeculativeTargetCommit(const torch::Tensor& accept_len, bool defer_verdict) override {
        if (!speculative_target_commit_enabled_) {
            return {};
        }
        last_prepare_defer_verdict_ = defer_verdict;
        recordEvent("prepare_target_commit");
        prepared_accept_len_ = accept_len.cpu().contiguous();
        if (speculative_target_prepare_throws_) {
            throw std::runtime_error("injected prepare exception");
        }
        return speculative_target_prepare_error_;
    }

    std::string settleSpeculativeTargetVerdict() override {
        if (!async_speculative_target_verdict_enabled_) {
            return {};
        }
        recordEvent("settle_target_verdict");
        ++speculative_target_verdict_count_;
        if (speculative_target_verdict_hook_) {
            return speculative_target_verdict_hook_();
        }
        return {};
    }

    std::string finishSpeculativeTargetCommit(bool commit) override {
        if (!speculative_target_commit_enabled_) {
            return {};
        }
        recordEvent(commit ? "commit_target" : "abort_target");
        if (commit) {
            ++speculative_target_commit_count_;
            speculative_target_state_committed_ = true;
            speculative_target_undo_retained_   = true;
            if (speculative_target_commit_throws_) {
                throw std::runtime_error("injected commit exception");
            }
            return {};
        } else {
            ++speculative_target_abort_count_;
            speculative_target_state_committed_ = false;
            speculative_target_undo_retained_   = false;
            return {};
        }
    }

    std::string finalizeSpeculativeTargetCommit() override {
        if (!speculative_target_commit_enabled_) {
            return {};
        }
        recordEvent("finalize_target");
        ++speculative_target_finalize_count_;
        speculative_target_undo_retained_ = false;
        return {};
    }

    void enableSpeculativeTargetCommit(std::string prepare_error = {}) {
        speculative_target_commit_enabled_ = true;
        speculative_target_prepare_error_  = std::move(prepare_error);
    }

    void enableAsyncSpeculativeTargetVerdict(std::function<std::string()> verdict_hook = {}) {
        async_speculative_target_verdict_enabled_ = true;
        speculative_target_verdict_hook_          = std::move(verdict_hook);
    }

    bool lastPrepareDeferVerdict() const {
        return last_prepare_defer_verdict_;
    }

    size_t speculativeTargetVerdictCount() const {
        return speculative_target_verdict_count_;
    }

    void setSpeculativeTargetPrepareThrows(bool enabled) {
        speculative_target_prepare_throws_ = enabled;
    }

    void setSpeculativeTargetCommitThrows(bool enabled) {
        speculative_target_commit_throws_ = enabled;
    }

    bool speculativeTargetStateCommitted() const {
        return speculative_target_state_committed_;
    }

    bool speculativeTargetUndoRetained() const {
        return speculative_target_undo_retained_;
    }

    const torch::Tensor& preparedAcceptLen() const {
        return prepared_accept_len_;
    }

    size_t speculativeTargetCommitCount() const {
        return speculative_target_commit_count_;
    }

    size_t speculativeTargetAbortCount() const {
        return speculative_target_abort_count_;
    }

    size_t speculativeTargetFinalizeCount() const {
        return speculative_target_finalize_count_;
    }
    void setPublicationResult(std::string error) {
        publication_error_ = std::move(error);
    }

    void setPublicationException(std::exception_ptr exception) {
        publication_exception_ = std::move(exception);
    }

    void setPublicationObserver(std::function<void()> observer) {
        publication_observer_ = std::move(observer);
    }

    void setEventLog(std::shared_ptr<std::vector<std::string>> events, std::string name) {
        event_log_  = std::move(events);
        event_name_ = std::move(name);
    }

    void prepareAttentionInputs(const GptModelInputs& inputs) override {
        if (input_observer_) {
            input_observer_(inputs);
        }
        prepared_attention_ = true;
        ++prepare_attention_count_;
        recordEvent("prepare_attention");
        if (prepare_input_holder.test_data.empty()) {
            return;
        }
        GptModelInputs expected_inputs = prepare_input_holder.get();
        checkTensorField("prepared input_lengths", inputs.input_lengths, expected_inputs.input_lengths);
        checkTensorField("prepared sequence_lengths", inputs.sequence_lengths, expected_inputs.sequence_lengths);
        checkTensorField("prepared prefix_lengths", inputs.prefix_lengths, expected_inputs.prefix_lengths);
        checkTensorField("prepared sequence_lengths_plus_1",
                         inputs.sequence_lengths_plus_1,
                         expected_inputs.sequence_lengths_plus_1);
        checkTensorField("prepared lm_output_indexes", inputs.lm_output_indexes, expected_inputs.lm_output_indexes);
    }

    void discardPreparedAttentionInputs() noexcept override {
        prepared_attention_ = false;
    }

    bool hasPreparedAttentionInputs() const {
        return prepared_attention_;
    }

    void checkTensorField(const char* name, const torch::Tensor& actual, const torch::Tensor& expected) {
        RTP_LLM_LOG_INFO("check %s", name);
        checkTensorEqual(actual, expected);
    }

    void checkInputs(const GptModelInputs& inputs) {
        if (input_observer_) {
            input_observer_(inputs);
        }
        GptModelInputs expected_inputs = input_holder.get();
        if (expected_is_target_verify_.has_value()) {
            EXPECT_EQ(inputs.is_target_verify, expected_is_target_verify_.value());
        }
        checkTensorField("combo_tokens", inputs.combo_tokens, expected_inputs.combo_tokens);
        checkTensorField("input_lengths", inputs.input_lengths, expected_inputs.input_lengths);
        checkTensorField("sequence_lengths", inputs.sequence_lengths, expected_inputs.sequence_lengths);
        checkTensorField("prefix_lengths", inputs.prefix_lengths, expected_inputs.prefix_lengths);
        checkTensorField("lm_output_indexes", inputs.lm_output_indexes, expected_inputs.lm_output_indexes);
        checkTensorField("last_hidden_states", inputs.last_hidden_states, expected_inputs.last_hidden_states);
        checkTensorField("combo_position_ids", inputs.combo_position_ids, expected_inputs.combo_position_ids);
        EXPECT_EQ(inputs.skip_lm_head, expected_inputs.skip_lm_head);
        EXPECT_EQ(inputs.capture_hidden_states, expected_inputs.capture_hidden_states);
    }

    void setOutputs(const vector<GptModelOutputs>& outputs) {
        output_holder.push(outputs);
    }

    void setInputs(const vector<GptModelInputs>& inputs) {
        input_holder.push(inputs);
    }

    void setInputObserver(std::function<void(const GptModelInputs&)> observer) {
        input_observer_ = std::move(observer);
    }

    void setPrepareInputs(const vector<GptModelInputs>& inputs) {
        prepare_input_holder.push(inputs);
    }

    void expectTargetVerify(bool expected) {
        expected_is_target_verify_ = expected;
    }

    bool hasPendingPrepareInputs() const {
        return !prepare_input_holder.test_data.empty();
    }

    size_t prepareAttentionCount() const {
        return prepare_attention_count_;
    }

    // Test stand-in for the shared MTP hidden buffer view (CP-local or DSpARK aux rows).
    void setMtpTargetHiddenStates(torch::Tensor rows) {
        mtp_target_hidden_rows_ = std::move(rows);
    }

    torch::Tensor getMtpTargetHiddenStates(int64_t num_tokens) override {
        mtp_hidden_requests.push_back(num_tokens);
        if (!mtp_target_hidden_rows_.defined()) {
            return torch::Tensor();
        }
        if (num_tokens < 0) {
            return mtp_target_hidden_rows_;
        }
        RTP_LLM_CHECK_WITH_INFO(num_tokens <= mtp_target_hidden_rows_.size(0),
                                "test MTP target hidden request exceeds local rows");
        return mtp_target_hidden_rows_.slice(0, 0, num_tokens);
    }

    bool hasMtpTargetHiddenBuffer() const override {
        return mtp_target_hidden_rows_.defined();
    }

    void setMtpLastHiddenStates(torch::Tensor rows) {
        mtp_last_hidden_rows_ = std::move(rows);
    }

    torch::Tensor getMtpLastHiddenStates(int64_t num_tokens) override {
        if (!mtp_last_hidden_rows_.defined()) {
            return torch::Tensor();
        }
        if (num_tokens < 0) {
            return mtp_last_hidden_rows_;
        }
        RTP_LLM_CHECK_WITH_INFO(num_tokens <= mtp_last_hidden_rows_.size(0),
                                "test MTP last-hidden request exceeds per-request rows");
        return mtp_last_hidden_rows_.slice(0, 0, num_tokens);
    }

    void setPostForwardInputMutation(torch::Tensor combo_tokens, torch::Tensor input_lengths) {
        post_forward_combo_tokens_  = std::move(combo_tokens);
        post_forward_input_lengths_ = std::move(input_lengths);
    }

    void setSkipInputCheck(bool skip_input_check) {
        skip_input_check_ = skip_input_check;
    }

    void setExpectedTargetVerify(const vector<bool>& expected) {
        for (bool value : expected) {
            expected_target_verify_.push(value);
        }
    }

    bool hasPendingTargetVerify() const {
        return !expected_target_verify_.empty();
    }

    void setForwardTrace(vector<string>* trace, string label) {
        forward_trace_       = trace;
        forward_trace_label_ = std::move(label);
    }

    void setForwardObserver(std::function<void()> observer) {
        forward_observer_ = std::move(observer);
    }

    std::vector<int64_t> mtp_hidden_requests;

private:
    void recordEvent(const char* event) {
        if (event_log_) {
            event_log_->push_back(event_name_ + "." + event);
        }
    }

    TestDataHolder<GptModelInputs>             input_holder;
    TestDataHolder<GptModelInputs>             prepare_input_holder;
    TestDataHolder<GptModelOutputs>            output_holder;
    torch::Tensor                              mtp_target_hidden_rows_;
    torch::Tensor                              mtp_last_hidden_rows_;
    torch::Tensor                              post_forward_combo_tokens_;
    torch::Tensor                              post_forward_input_lengths_;
    queue<bool>                                expected_target_verify_;
    vector<string>*                            forward_trace_ = nullptr;
    string                                     forward_trace_label_;
    bool                                       skip_input_check_ = false;
    size_t                                     forward_count_    = 0;
    std::optional<bool>                        expected_is_target_verify_;
    HiddenStateCaptureReservationPtr           capture_admission_;
    std::vector<std::pair<int64_t, int64_t>>   capture_reservation_attempts_;
    std::vector<std::pair<int64_t, int64_t>>   captured_requests_;
    bool                                       async_speculative_target_verdict_enabled_ = false;
    bool                                       fast_greedy_mtp_sampling_enabled_         = false;
    bool                                       last_prepare_defer_verdict_               = false;
    size_t                                     speculative_target_verdict_count_         = 0;
    std::function<std::string()>               speculative_target_verdict_hook_;
    std::string                                publication_error_;
    std::exception_ptr                         publication_exception_;
    std::function<void()>                      publication_observer_;
    std::function<void()>                      forward_observer_;
    std::function<void(const GptModelInputs&)> input_observer_;
    std::shared_ptr<std::vector<std::string>>  event_log_;
    std::string                                event_name_;
    bool                                       prepared_attention_                 = false;
    size_t                                     prepare_attention_count_            = 0;
    bool                                       speculative_target_commit_enabled_  = false;
    bool                                       speculative_target_prepare_throws_  = false;
    bool                                       speculative_target_commit_throws_   = false;
    bool                                       speculative_target_state_committed_ = false;
    bool                                       speculative_target_undo_retained_   = false;
    std::string                                speculative_target_prepare_error_;
    torch::Tensor                              prepared_accept_len_;
    size_t                                     speculative_target_commit_count_   = 0;
    size_t                                     speculative_target_abort_count_    = 0;
    size_t                                     speculative_target_finalize_count_ = 0;
};

class FakeFastTopKSampler: public spec::FastTopKSampler {
public:
    FakeFastTopKSampler(): spec::FastTopKSampler(torch::Tensor()) {}

    spec::FastTopKSamplerOutput forward(const torch::Tensor& logits, int top_k = 1) override {
        ++forward_count_;
        checkInputs(logits);
        auto output = output_holder.get();
#if USING_CUDA || USING_ROCM
        // Production FastTopKSampler returns device-resident probabilities.
        if (output.all_probs.defined() && output.all_probs.is_cpu()) {
            output.all_probs = output.all_probs.to(torch::kCUDA);
        }
#endif
        return output;
    }

    size_t forwardCount() const {
        return forward_count_;
    }

    void checkInputs(const torch::Tensor& logits) {
        auto expected_logits = logits_holder.get();
        RTP_LLM_LOG_INFO("check fast_topk_sampler logits");
        checkTensorEqual(logits, expected_logits);
    }

    void setOutputs(const vector<spec::FastTopKSamplerOutput>& outputs) {
        output_holder.push(outputs);
    }

    void setInputs(const vector<torch::Tensor>& inputs) {
        logits_holder.push(inputs);
    }

private:
    TestDataHolder<torch::Tensor>               logits_holder;
    TestDataHolder<spec::FastTopKSamplerOutput> output_holder;
    size_t                                      forward_count_ = 0;
};

class FakeSpeculativeSampler: public spec::SpeculativeSampler {
public:
    FakeSpeculativeSampler(size_t propose_step): spec::SpeculativeSampler(torch::Tensor(), propose_step) {}

    spec::SpeculativeSamplerOutput forward(const spec::SpeculativeSamplingParams& params,
                                           SamplerOutput&                         draft_sampler_output,
                                           SamplerOutput&                         target_sampler_output) override {
        ++forward_count_;
        last_params = params;
        return output_holder.get();
    }

    spec::SpeculativeSamplingParams last_params;

    size_t forwardCount() const {
        return forward_count_;
    }

    void checkInputs(const std::list<GenerateStreamPtr>& streams,
                     SamplerOutput&                      draft_sampler_output,
                     SamplerOutput&                      target_sampler_output) {
        auto [expected_draft_sampler_input, expected_target_sampler_input] = input_holder.get();
        RTP_LLM_LOG_INFO("check draft_sampler_output.token_ids");
        checkTensorEqual(draft_sampler_output.token_ids, expected_draft_sampler_input.token_ids);
        RTP_LLM_LOG_INFO("check draft_sampler_output.all_probs");
        checkTensorEqual(draft_sampler_output.all_probs, expected_draft_sampler_input.all_probs);
        RTP_LLM_LOG_INFO("check target_sampler_output.all_probs");
        checkTensorEqual(target_sampler_output.all_probs, expected_target_sampler_input.all_probs);
    }

    void setOutputs(const vector<spec::SpeculativeSamplerOutput>& outputs) {
        output_holder.push(outputs);
    }

    void setInputs(const pair<SamplerOutput, SamplerOutput>& inputs) {
        input_holder.push(inputs);
    }

private:
    TestDataHolder<pair<SamplerOutput, SamplerOutput>> input_holder;
    TestDataHolder<spec::SpeculativeSamplerOutput>     output_holder;
    size_t                                             forward_count_ = 0;
};

class FakeSampler: public Sampler {
public:
    FakeSampler(const SamplerInitParams& params): Sampler(params) {}

    SamplerOutput forward(const SamplerInputs& inputs) override {
        ++forward_count_;
        last_all_probs_defined_ =
            inputs.all_probs.defined() || inputs.probability_output != SamplerProbabilityOutput::NONE;
        if (inputs.logits_processor_states_ptr) {
            inputs.logits_processor_states_ptr->batchProcess(inputs);
        }
        // Keep output row restoration when substituting the sampling result.
        checkInputs(inputs);
        auto output = output_holder.get();
        return inputs.row_mapping ? scatterSamplingRows(output, inputs.row_mapping->dense_to_packed) : output;
    }

    size_t forwardCount() const {
        return forward_count_;
    }

    std::optional<bool> lastAllProbsDefined() const {
        return last_all_probs_defined_;
    }

    void checkInputs(const SamplerInputs& inputs) {
        auto expected_inputs = input_holder.get();
        RTP_LLM_LOG_INFO("check sampler logits");
        checkTensorEqual(inputs.logits, expected_inputs.logits);
    }

    void setInputs(const vector<SamplerInputs>& inputs) {
        input_holder.push(inputs);
    }

    void setOutputs(const vector<SamplerOutput>& outputs) {
        output_holder.push(outputs);
    }

private:
    TestDataHolder<SamplerInputs> input_holder;
    TestDataHolder<SamplerOutput> output_holder;
    size_t                        forward_count_ = 0;
    std::optional<bool>           last_all_probs_defined_;
};

class RejectDraftTokenSpecProcessor: public BaseLogitsProcessor {
public:
    explicit RejectDraftTokenSpecProcessor(int32_t rejected_token, int64_t accepted_token_len, int max_drafts = -1):
        rejected_token_(rejected_token), accepted_token_len_(accepted_token_len), max_drafts_(max_drafts) {}

    std::optional<ErrorInfo> process(const SamplerInputs& inputs, size_t start_idx, size_t finish_idx) override {
        inputs.logits.narrow(0, start_idx, finish_idx - start_idx).fill_(BaseLogitsProcessor::neg_inf);
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t num_new_tokens) override {
        accepted_token_len_ += num_new_tokens;
        return std::nullopt;
    }

    bool isStateful() const override {
        return true;
    }

    int64_t acceptedTokenLen() const override {
        return accepted_token_len_;
    }

    MtpProcessorCapability mtpCapability() const override {
        return {MtpProcessorMode::SPEC_VERIFY, {}};
    }

    ErrorResult<int> prepareSpeculative(const SpecLogitsProcessorRequest& request) override {
        {
            std::lock_guard<std::mutex> lock(observation_mutex_);
            invocation_thread_id_ = std::this_thread::get_id();
            observed_draft_tokens_.clear();
            if (request.draft_tokens != nullptr && request.propose_step > 0) {
                observed_draft_tokens_.assign(request.draft_tokens, request.draft_tokens + request.propose_step);
            }
        }
        if (request.propose_step <= 0 || request.bitmask_cpu_out == nullptr) {
            return ErrorResult<int>(int(request.propose_step));
        }
        std::fill_n(request.bitmask_cpu_out,
                    static_cast<size_t>(request.propose_step + 1) * request.bitmask_size_int32,
                    SpecLogitsProcessorRequest::kBitmaskAllowAll);
        if (request.bitmask_size_int32 > 0 && rejected_token_ >= 0
            && static_cast<size_t>(rejected_token_) < request.vocab_size) {
            request.bitmask_cpu_out[rejected_token_ / 32] &= ~(1u << (rejected_token_ % 32));
        }
        if (request.draft_tokens != nullptr && request.draft_tokens[0] == rejected_token_) {
            return ErrorResult<int>(0);
        }
        return ErrorResult<int>(max_drafts_ < 0 ? int(request.propose_step) :
                                                  std::min(max_drafts_, int(request.propose_step)));
    }

    std::thread::id invocationThreadId() const {
        std::lock_guard<std::mutex> lock(observation_mutex_);
        return invocation_thread_id_;
    }

    std::vector<int32_t> observedDraftTokens() const {
        std::lock_guard<std::mutex> lock(observation_mutex_);
        return observed_draft_tokens_;
    }

private:
    int32_t rejected_token_;
    int64_t accepted_token_len_;
    int     max_drafts_;

    mutable std::mutex   observation_mutex_;
    std::thread::id      invocation_thread_id_;
    std::vector<int32_t> observed_draft_tokens_;
};

class DelayedSpecProcessor: public RejectDraftTokenSpecProcessor {
public:
    using RejectDraftTokenSpecProcessor::RejectDraftTokenSpecProcessor;

    ErrorResult<int> prepareSpeculative(const SpecLogitsProcessorRequest& request) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        return RejectDraftTokenSpecProcessor::prepareSpeculative(request);
    }
};

class TestableMtpExecutor: public MtpExecutor {
public:
    using MtpExecutor::MtpExecutor;
    using MtpExecutor::asyncPrepareAllowed;
    using MtpExecutor::dispatchDecodeAsync;
    using MtpExecutor::dispatchDecodeOutput;
    using MtpExecutor::prepareDecodeDeviceStates;
    using MtpExecutor::waitPendingTargetCommit;
    using MtpExecutor::prepareAndCommitSpeculativeTargetState;
    using MtpExecutor::reduceSpeculativeTargetPrepareStatus;
    using MtpExecutor::rendezvousSpeculativeTargetPhaseStatus;
    using MtpExecutor::rendezvousSpeculativeTargetSamplingStatus;
    using MtpExecutor::runTargetVerifyForward;
    using MtpExecutor::validateSpeculativeTargetExecutionPolicy;
};

TEST(MtpExecutorPolicyTest, TargetHooksDisableSpeculativeAsyncPrepare) {
    EXPECT_TRUE(TestableMtpExecutor::asyncPrepareAllowed(/*requested=*/true, /*target_commit_hooks=*/false));
    EXPECT_FALSE(TestableMtpExecutor::asyncPrepareAllowed(/*requested=*/true, /*target_commit_hooks=*/true));
    EXPECT_FALSE(TestableMtpExecutor::asyncPrepareAllowed(/*requested=*/false, /*target_commit_hooks=*/false));
    EXPECT_FALSE(TestableMtpExecutor::asyncPrepareAllowed(/*requested=*/false, /*target_commit_hooks=*/true));
}

TEST(MtpExecutorPolicyTest, TargetHooksRejectEplbBeforeForward) {
    EXPECT_TRUE(TestableMtpExecutor::validateSpeculativeTargetExecutionPolicy(
                    /*target_commit_hooks=*/false, /*eplb_enabled=*/true)
                    .ok());
    EXPECT_TRUE(TestableMtpExecutor::validateSpeculativeTargetExecutionPolicy(
                    /*target_commit_hooks=*/true, /*eplb_enabled=*/false)
                    .ok());
    const auto unsupported = TestableMtpExecutor::validateSpeculativeTargetExecutionPolicy(
        /*target_commit_hooks=*/true, /*eplb_enabled=*/true);
    EXPECT_EQ(unsupported.code(), absl::StatusCode::kFailedPrecondition);
    EXPECT_NE(std::string(unsupported.message()).find("do not yet support EPLB"), std::string::npos);
}

struct MtpExecutorComponents {
    std::unique_ptr<TestableMtpExecutor>    executor;
    std::unique_ptr<FakeModel>              fake_target_model;
    std::unique_ptr<FakeModel>              fake_draft_model;
    std::unique_ptr<FakeModel>              fake_draft_prefill_model;
    std::unique_ptr<FakeFastTopKSampler>    fake_fast_topk_sampler;
    std::unique_ptr<FakeSpeculativeSampler> fake_speculative_sampler;
    std::unique_ptr<FakeSampler>            fake_sampler;
    ModelConfig                             model_config;
    RuntimeConfig                           runtime_config;
    ResourceContext                         resource_context;
};

class ScopedMtpMetricsServing {
public:
    ScopedMtpMetricsServing() {
        if (const char* gate = std::getenv("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE")) {
            old_gate_ = gate;
        }
        ::unsetenv("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE");
        startKmonServiceStatus(nullptr);
        setKmonServiceServing(true);
    }
    ~ScopedMtpMetricsServing() {
        stopKmonServiceStatus();
        if (old_gate_) {
            ::setenv("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE", old_gate_->c_str(), 1);
        }
    }

private:
    std::optional<std::string> old_gate_;
};

class MtpExecutorTest: public DeviceTestBase {
public:
    void runMultiBatchDecode(bool use_mtp_hidden_buffer);
    void runMainThreadWaitScenario(int gamma, bool with_processor, bool bookkeeping_already_done = false);

    GenerateStreamPtr createContextStream(const ModelConfig&     model_config,
                                          const RuntimeConfig&   runtime_config,
                                          const ResourceContext& resource_context,
                                          const vector<int>&     input_ids,
                                          int                    max_new_tokens       = -1,
                                          bool                   capture_hidden_states = false) {
        std::shared_ptr<GenerateInput> query = make_shared<GenerateInput>();
        query->input_ids       = torch::tensor(std::vector<int32_t>(input_ids.begin(), input_ids.end()), torch::kInt32);
        query->generate_config = make_shared<GenerateConfig>();
        query->generate_config->capture_hidden_states = capture_hidden_states;
        if (capture_hidden_states) {
            query->generate_config->reuse_cache = false;
        }
        if (max_new_tokens >= 0) {
            query->generate_config->max_new_tokens = max_new_tokens;
        }
        GenerateStreamPtr stream =
            make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        return stream;
    }

    GenerateStreamPtr createDecodeStream(const ModelConfig&          model_config,
                                         const RuntimeConfig&        runtime_config,
                                         const ResourceContext&      resource_context,
                                         const vector<int>&          input_ids,
                                         const StreamSpecUpdateInfo& spec_update_info) {
        GenerateStreamPtr stream = createContextStream(model_config, runtime_config, resource_context, input_ids);

        auto sp_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buffer->tokens = torch::tensor({-1, -1}, torch::kInt32).reshape({1, 2});

        stream->setSPOutputBuffer(sp_buffer);
        stream->specUpdate(spec_update_info);
        return stream;
    }

    void checkOutput(const GenerateStreamPtr& stream,
                     const vector<int>&       expect_token_ids,
                     const vector<int>&       expect_propose_tokens,
                     const vector<float>&     expect_all_probs,
                     const vector<float>&     expect_last_hidden_states) {
        auto token_ids = stream->getCompleteTokenIds()->completeTokenIdsVec(0);
        EXPECT_EQ(expect_token_ids, token_ids);

        auto sp_output_buffer = stream->getSPOutputBuffer();
        auto tokens           = sp_output_buffer->tokens;
        auto tokens_h         = tokens.cpu().clone();
        if (sp_output_buffer->propose_tokens_gpu.defined()) {
            // Async device state carries the new proposal only in the GPU
            // mirror; the legacy CPU proposal slot intentionally stays stale.
            ASSERT_FALSE(expect_propose_tokens.empty());
            EXPECT_EQ(expect_propose_tokens.front(), tokens_h.reshape({-1})[0].item<int32_t>());
            EXPECT_EQ(vector<int>(expect_propose_tokens.begin() + 1, expect_propose_tokens.end()),
                      toVec<int>(sp_output_buffer->propose_tokens_gpu));
        } else {
            EXPECT_EQ(expect_propose_tokens, toVec<int>(tokens_h));
        }

        auto all_probs   = sp_output_buffer->all_probs;
        auto all_probs_h = all_probs.is_cuda() ? all_probs.cpu() : all_probs;
        EXPECT_EQ(expect_all_probs, toVec<float>(all_probs_h));

        if (expect_last_hidden_states.size() > 0) {
            auto last_hidden_states   = sp_output_buffer->hidden_states;
            auto last_hidden_states_h = last_hidden_states.is_cuda() ? last_hidden_states.cpu() : last_hidden_states;
            EXPECT_EQ(expect_last_hidden_states, toVec<float>(last_hidden_states_h));
        } else {
            EXPECT_TRUE(!sp_output_buffer->hidden_states.defined());
        }
    }

    MtpExecutorComponents createMtpExecutorComponents(const MtpExecutorTestConfig& test_config,
                                                      const CacheConfig*           cache_config_override = nullptr) {
        CustomConfig               config;
        ModelConfig                model_config;
        RuntimeConfig              runtime_config;
        KVCacheConfig              kv_cache_config;
        ResourceContext            resource_context;
        SpeculativeExecutionConfig sp_config;

        model_config.max_seq_len                           = test_config.max_seq_len;
        model_config.vocab_size                            = test_config.vocab_size;
        model_config.num_layers                            = test_config.num_layers;
        model_config.attn_config.rope_config.index_factor  = test_config.position_id_len_factor;
        if (test_config.enable_hidden_state_capture) {
            model_config.hidden_state_capture_layer_ids = {0};
        }
        sp_config.type                                     = test_config.sp_type;
        sp_config.gen_num_per_cycle                        = test_config.gen_num_per_cycle;
        sp_config.sp_dspark_mask_token_id                  = test_config.dspark_mask_token_id;
        if (test_config.sp_type == SP_TYPE_DFLASH) {
            sp_config.sp_dspark_sample_from_anchor = false;
        }

        resource_context.cache_manager =
            std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                                            /*block_num=*/10,
                                                                            /*tokens_per_block=*/2,
                                                                            rtp_llm::TYPE_INT8,
                                                                            /*local_head_num_kv=*/128,
                                                                            /*size_per_head=*/256));
        resource_context.role_type = test_config.role_type;

        EngineInitParams params = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
        // createEngineInitParams resets MM defaults; apply the requested style afterwards.
        model_config.mm_model_config.mm_position_ids_style              = test_config.mm_position_ids_style;
        params.model_config_.mm_model_config.mm_position_ids_style      = test_config.mm_position_ids_style;
        params.sp_config                                                = sp_config;
        params.pd_sep_config.role_type                                  = test_config.role_type;
        params.parallelism_config.role_type                             = test_config.role_type;
        params.parallelism_config.tp_size                               = test_config.tp_size;
        params.parallelism_config.world_size                            = test_config.tp_size;
        params.profiling_debug_logging_config.enable_batch_record       = test_config.enable_batch_record;
        params.profiling_debug_logging_config.record_decode_sample_rate = test_config.record_decode_sample_rate;
        if (test_config.vocab_size_override > 0) {
            params.model_config_.vocab_size = test_config.vocab_size_override;
        }

        ModelConfig score_cache_model_config   = params.model_config_;
        ModelConfig propose_cache_model_config = params.model_config_;
        score_cache_model_config.num_layers    = 1;
        propose_cache_model_config.num_layers  = 1;
        setDefaultMhaKVCacheSpecDescs(score_cache_model_config);
        setDefaultMhaKVCacheSpecDescs(propose_cache_model_config);

        KVCacheConfig test_kv_cache_config;
        test_kv_cache_config.test_block_num            = 10;
        test_kv_cache_config.seq_size_per_block        = 2;
        test_kv_cache_config.kernel_seq_size_per_block = 2;

        auto configure_cache_model = [](ModelConfig& cache_model_config) {
            cache_model_config.data_type                           = rtp_llm::TYPE_INT8;
            cache_model_config.attn_config.kv_head_num             = 128;
            cache_model_config.attn_config.size_per_head           = 256;
            cache_model_config.attn_config.tokens_per_block        = 2;
            cache_model_config.attn_config.kernel_tokens_per_block = 2;
            cache_model_config.attn_config.kv_cache_dtype          = KvCacheDataType::BASE;
        };
        configure_cache_model(score_cache_model_config);
        configure_cache_model(propose_cache_model_config);

        auto cache_sp_config              = sp_config;
        cache_sp_config.gen_num_per_cycle = 1;
        auto           cache_config       = CacheConfigCreator::createConfig(score_cache_model_config,
                                                             params.parallelism_config,
                                                             test_kv_cache_config,
                                                             cache_sp_config,
                                                             &propose_cache_model_config,
                                                             /*is_mtp=*/true,
                                                             /*is_eagle=*/false);
        const uint32_t local_block_num    = CacheConfigCreator::computeLocalBlockNum(cache_config,
                                                                                  score_cache_model_config,
                                                                                  params.runtime_config,
                                                                                  test_kv_cache_config,
                                                                                  params.parallelism_config,
                                                                                  /*warm_up_result=*/std::nullopt,
                                                                                  cache_sp_config);
        cache_config.finalizeBlockNums(local_block_num, params.runtime_config);

        if (cache_config_override != nullptr) {
            cache_config = *cache_config_override;
        }

        // Create propose model engine init params
        auto mtp_model_params   = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
        auto mtp_params         = std::make_unique<EngineInitParams>(params);
        mtp_params->py_sp_model = py::none();
        if (test_config.sp_type == SP_TYPE_DSPARK) {
            auto       markov_options    = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
            const auto markov_vocab_size = static_cast<int64_t>(params.model_config_.vocab_size);
            mtp_params->gpt_weights.dspark_markov_w1 = torch::zeros({markov_vocab_size, 1}, markov_options);
            mtp_params->gpt_weights.dspark_markov_w2 = torch::zeros({markov_vocab_size, 1}, markov_options);
        }

        mtp_model_params->push_back(std::move(mtp_params));

        auto propose_params = std::make_unique<ProposeModelEngineInitParams>(
            test_config.sp_type, sp_config.gen_num_per_cycle, std::move(mtp_model_params));

        // Create cache managers
        auto cache_manager = std::make_shared<KVCacheManager>(cache_config);
        cache_manager->init();

        // Create MtpExecutor
        auto executor = std::make_unique<TestableMtpExecutor>(params, propose_params, cache_manager);

        // Create fake models
        GptModelInitParams target_model_params(
            {params.gpt_weights,
             Executor::genModelDescription(
                 params.model_config_, params.parallelism_config, params.eplb_config, params.moe_config),
             std::nullopt,
             params.model_id,
             params.parallelism_config});

        GptModelInitParams draft_model_params(
            {params.gpt_weights,
             Executor::genModelDescription(
                 params.model_config_, params.parallelism_config, params.eplb_config, params.moe_config),
             std::nullopt,
             params.model_id,
             params.parallelism_config});

        target_model_params.hidden_state_capture_layer_ids =
            selectHiddenStateCaptureLayerIds(HiddenStateCaptureModelRole::TARGET,
                                             test_config.role_type,
                                             false,
                                             model_config.hidden_state_capture_layer_ids);
        auto fake_target_model        = std::make_unique<FakeModel>(target_model_params);
        auto fake_draft_model         = std::make_unique<FakeModel>(draft_model_params);
        auto fake_draft_prefill_model = std::make_unique<FakeModel>(draft_model_params);
        auto fake_fast_topk_sampler   = std::make_unique<FakeFastTopKSampler>();
        auto fake_speculative_sampler = std::make_unique<FakeSpeculativeSampler>(sp_config.gen_num_per_cycle);
        auto fake_sampler             = std::make_unique<FakeSampler>(SamplerInitParams{});

        MtpExecutorComponents components;
        components.executor                 = std::move(executor);
        components.fake_target_model        = std::move(fake_target_model);
        components.fake_draft_model         = std::move(fake_draft_model);
        components.fake_draft_prefill_model = std::move(fake_draft_prefill_model);
        components.fake_fast_topk_sampler   = std::move(fake_fast_topk_sampler);
        components.fake_speculative_sampler = std::move(fake_speculative_sampler);
        components.fake_sampler             = std::move(fake_sampler);
        components.model_config             = model_config;
        components.runtime_config           = runtime_config;
        components.resource_context         = resource_context;

        return components;
    }

    void setupFakeModels(MtpExecutor*                            executor,
                         std::unique_ptr<FakeModel>              fake_target_model,
                         std::unique_ptr<FakeModel>              fake_draft_model,
                         std::unique_ptr<FakeFastTopKSampler>    fake_fast_topk_sampler,
                         std::unique_ptr<FakeSpeculativeSampler> fake_speculative_sampler,
                         std::unique_ptr<FakeSampler>            fake_sampler,
                         std::unique_ptr<FakeModel>              fake_draft_prefill_model = nullptr) {
        executor->setTargetModel(std::move(fake_target_model));
        executor->setDraftModel(std::move(fake_draft_model));
        if (fake_draft_prefill_model) {
            executor->setDraftPrefillModel(std::move(fake_draft_prefill_model));
        }
        executor->setFastTopKSampler(std::move(fake_fast_topk_sampler));
        executor->setSpeculativeSampler(std::move(fake_speculative_sampler));
        executor->setSampler(std::move(fake_sampler));
    }

    bool enable_frontend_metrics = false;

    void runTargetOnlyPrefillScenario(RoleType                   role_type,
                                      bool                       simulate_multi_dp,
                                      bool                       expect_draft_forward,
                                      bool                       simulate_cp_mutation    = false,
                                      bool             cancel_capture_during_forward = false,
                                      SpeculativeType            sp_type                 = SP_TYPE_MTP,
                                      bool                       existing_stream_error   = false,
                                      bool             reject_capture_admission      = false,
                                      bool             explicit_capture              = false,
                                      const ErrorInfo& capture_error                 = {}) {
        MtpExecutorTestConfig test_config;
        test_config.role_type = role_type;
        test_config.sp_type   = sp_type;
        test_config.enable_hidden_state_capture = true;
        if (sp_type == SP_TYPE_DSPARK) {
            test_config.dspark_mask_token_id = 0;
        }
        auto components = createMtpExecutorComponents(test_config);
        if (simulate_multi_dp) {
            ASSERT_EQ(components.executor->parallelism_config_.tp_size, 1);
            components.executor->parallelism_config_.dp_size    = 2;
            components.executor->parallelism_config_.world_size = 2;
        }
        if (simulate_cp_mutation) {
            components.executor->parallelism_config_.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
        }

        auto target_only_stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3}, 0);
        target_only_stream->generateConfig()->frontend_metric_streaming = enable_frontend_metrics;
        const bool expect_frontend_samples = enable_frontend_metrics && isKmonMetricReportingEnabled();
        EXPECT_TRUE(target_only_stream->generateConfig()->isPrefillOnly());
        EXPECT_FALSE(target_only_stream->generateConfig()->capture_hidden_states);
        target_only_stream->generateConfig()->capture_hidden_states = explicit_capture;
        EXPECT_TRUE(target_only_stream->generateConfig()->reuse_cache);
        if (explicit_capture) {
            target_only_stream->generateConfig()->reuse_cache = false;
        }
        EXPECT_FALSE(target_only_stream->reuseCache());
        auto                             cancellation_count = std::make_shared<std::atomic<int>>(0);
        HiddenStateCaptureReservationPtr capture_reservation;
        if (!reject_capture_admission) {
            capture_reservation = std::make_shared<HiddenStateCaptureReservation>(
                [cancellation_count]() noexcept { ++*cancellation_count; });
        }
        components.fake_target_model->setCaptureAdmission(capture_reservation);
        bool cancelled_during_forward = false;

        auto target_input                  = GptModelInputs{};
        target_input.combo_tokens          = torch::tensor({0, 1, 2, 3}, torch::kInt32);
        target_input.input_lengths         = torch::tensor({4}, torch::kInt32);
        target_input.prefix_lengths        = torch::tensor({0}, torch::kInt32);
        target_input.lm_output_indexes     = torch::tensor({3}, torch::kInt32);
        target_input.skip_lm_head          = true;
        target_input.capture_hidden_states = !reject_capture_admission;

        auto target_output = GptModelOutputs{};
        target_output.hidden_state_capture_error = capture_error;
        target_output.all_hidden_states =
            torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f}).reshape({4, 2});
        vector<string> forward_trace;
        components.fake_target_model->setInputs({target_input});
        components.fake_target_model->setOutputs({target_output});
        components.fake_target_model->setForwardTrace(&forward_trace, "target");
        if (existing_stream_error || cancel_capture_during_forward) {
            components.fake_target_model->setForwardObserver([target_only_stream,
                                                              capture_reservation,
                                                              &forward_trace,
                                                              &cancelled_during_forward,
                                                              existing_stream_error,
                                                              cancel_capture_during_forward] {
                // Exercise cancellation after the gather decision without
                // pretending this model fake implements publisher health.
                if (cancel_capture_during_forward) {
                    EXPECT_TRUE(capture_reservation->active());
                    capture_reservation->cancel();
                    cancelled_during_forward = true;
                }
                if (existing_stream_error) {
                    target_only_stream->reportError(ErrorCode::INVALID_PARAMS, "existing request error");
                    forward_trace.push_back("target.request_error_reported");
                }
            });
        }
        auto* draft_forward_model =
            sp_type == SP_TYPE_DSPARK ? components.fake_draft_prefill_model.get() : components.fake_draft_model.get();
        draft_forward_model->setForwardTrace(&forward_trace, "draft");

        if (simulate_cp_mutation) {
            components.fake_target_model->setPostForwardInputMutation(torch::tensor({0, 1}, torch::kInt32),
                                                                      torch::tensor({2}, torch::kInt32));
            components.fake_target_model->setMtpTargetHiddenStates(target_output.all_hidden_states.narrow(0, 0, 2));
            EXPECT_TRUE(components.fake_target_model->hasMtpTargetHiddenBuffer());
        }

        if (expect_draft_forward) {
            auto draft_input                  = GptModelInputs{};
            draft_input.combo_tokens          = sp_type == SP_TYPE_DSPARK ? torch::tensor({0, 1, 2, 3}, torch::kInt32) :
                                                                            torch::tensor({1, 2, 3, 0}, torch::kInt32);
            draft_input.input_lengths         = torch::tensor({4}, torch::kInt32);
            draft_input.prefix_lengths        = torch::tensor({0}, torch::kInt32);
            draft_input.lm_output_indexes     = torch::tensor({3}, torch::kInt32);
            draft_input.last_hidden_states    = simulate_cp_mutation ? target_output.all_hidden_states.narrow(0, 0, 2) :
                                                                       target_output.all_hidden_states;
            draft_input.skip_lm_head          = true;
            draft_input.capture_hidden_states = false;
            draft_forward_model->setInputs({draft_input});
            draft_forward_model->setOutputs({GptModelOutputs{}});
        }

        auto* target_model        = components.fake_target_model.get();
        auto* draft_model         = draft_forward_model;
        auto* draft_sampler       = components.fake_fast_topk_sampler.get();
        auto* speculative_sampler = components.fake_speculative_sampler.get();
        auto* target_sampler      = components.fake_sampler.get();
        setupFakeModels(components.executor.get(),
                        std::move(components.fake_target_model),
                        std::move(components.fake_draft_model),
                        std::move(components.fake_fast_topk_sampler),
                        std::move(components.fake_speculative_sampler),
                        std::move(components.fake_sampler),
                        std::move(components.fake_draft_prefill_model));

        const auto request_id = target_only_stream->streamId();
        auto       reservation =
            components.executor->tryReserveHiddenStateCapture(request_id, target_only_stream->inputLength());
        ASSERT_EQ(reservation.ok(), !reject_capture_admission);
        ASSERT_EQ(reservation.value(), capture_reservation);
        target_only_stream->setHiddenStateCaptureReservation(std::move(reservation.value()));
        EXPECT_EQ(target_only_stream->hasHiddenStateCaptureReservation(), !reject_capture_admission);
        ASSERT_FALSE(target_only_stream->hasError());
        auto status = components.executor->process(ScheduleOutput{{target_only_stream}});
        ASSERT_TRUE(status.ok());
        if (existing_stream_error) {
            EXPECT_TRUE(target_only_stream->hasError());
            auto output = target_only_stream->nextOutput();
            ASSERT_FALSE(output.ok());
            EXPECT_EQ(output.status().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(target_only_stream->stopReason(), "existing request error");
            EXPECT_NE(output.status().ToString().find("existing request error"), std::string::npos);
        } else if (explicit_capture && capture_error.hasError()) {
            EXPECT_TRUE(target_only_stream->hasError());
            auto output = target_only_stream->nextOutput();
            ASSERT_FALSE(output.ok());
            EXPECT_EQ(output.status().code(), ErrorCode::EXECUTION_EXCEPTION);
            EXPECT_NE(output.status().code(), ErrorCode::HIDDEN_STATE_CAPTURE_BACKPRESSURE);
            EXPECT_EQ(output.status().ToString(), capture_error.ToString());
            EXPECT_FALSE(target_only_stream->hasOutput());
            EXPECT_FALSE(target_only_stream->hasHiddenStateCaptureReservation());
            EXPECT_FALSE(capture_reservation->active());
            EXPECT_EQ(cancellation_count->load(), 1);
        } else {
            EXPECT_FALSE(target_only_stream->hasError());
            EXPECT_TRUE(target_only_stream->hasEvent(StreamEvents::GenerateDone));
            EXPECT_EQ(target_only_stream->getCompleteTokenIds()->completeTokenIdsVec(0), (vector<int>{0, 1, 2, 3}));
            EXPECT_EQ(target_only_stream->outputTokenLen(), 0);
            EXPECT_EQ(target_only_stream->getSPOutputBuffer(), nullptr);

            auto output = target_only_stream->nextOutput();
            ASSERT_TRUE(output.ok());
            ASSERT_EQ(output.value().generate_outputs.size(), 1);
            EXPECT_TRUE(output.value().generate_outputs[0].finished);
            EXPECT_EQ(output.value().generate_outputs[0].output_ids.sizes(), (torch::IntArrayRef{1, 0}));
            if (expect_frontend_samples) {
                EXPECT_EQ(output.value().frontend_context_token_num, 4);
                EXPECT_EQ(output.value().frontend_context_token_num_with_cache, 4);
                ASSERT_TRUE(output.value().frontend_context_execute_time_us.has_value());
                EXPECT_GT(*output.value().frontend_context_execute_time_us, 0);
                EXPECT_EQ(output.value().frontend_context_execute_time_with_cache_us,
                          output.value().frontend_context_execute_time_us);
                EXPECT_EQ(target_only_stream->frontendContextTokenNum(), 4);
                EXPECT_EQ(target_only_stream->frontendContextExecuteTimeUs(),
                          *output.value().frontend_context_execute_time_us);
            } else {
                EXPECT_FALSE(output.value().frontend_context_token_num.has_value());
                EXPECT_FALSE(output.value().frontend_context_execute_time_us.has_value());
            }
            EXPECT_FALSE(target_only_stream->hasOutput());
        }

        vector<string> expected_forward_trace{"target"};
        if (existing_stream_error) {
            expected_forward_trace.push_back("target.request_error_reported");
        }
        if (expect_draft_forward) {
            expected_forward_trace.push_back("draft");
        }
        EXPECT_EQ(cancelled_during_forward, cancel_capture_during_forward);
        if (cancel_capture_during_forward) {
            EXPECT_FALSE(capture_reservation->active());
            EXPECT_EQ(cancellation_count->load(), 1);
        }
        EXPECT_EQ(forward_trace, expected_forward_trace);
        EXPECT_EQ(target_model->forwardCount(), 1);
        EXPECT_EQ(draft_model->forwardCount(), expect_draft_forward ? 1 : 0);
        EXPECT_EQ(draft_sampler->forwardCount(), 0);
        EXPECT_EQ(speculative_sampler->forwardCount(), 0);
        EXPECT_EQ(target_sampler->forwardCount(), 0);
        EXPECT_TRUE(draft_model->captureReservationAttempts().empty());

        EXPECT_TRUE(draft_model->capturedRequests().empty());
        EXPECT_EQ(target_model->captureReservationAttempts(), (vector<pair<int64_t, int64_t>>{{request_id, 4}}));
        EXPECT_EQ(target_model->capturedRequests(),
                  reject_capture_admission ? (vector<pair<int64_t, int64_t>>{}) :
                                             (vector<pair<int64_t, int64_t>>{{request_id, 4}}));
    }

    void runSnapshotFaultScenario(const char* directory);
    void runSingleBatchPrefillScenario(bool                         simulate_cp_mutation,
                                       bool                         with_cp_hidden_buffers = true,
                                       const MtpExecutorTestConfig* config_override        = nullptr,
                                       MtpExecutorComponents*       out                    = nullptr,
                                       std::optional<bool>          capture_hidden_states  = std::nullopt);
    void runSingleBatchDecodeScenario(bool                         with_prefill_only,
                                      const MtpExecutorTestConfig* config_override   = nullptr,
                                      int64_t*                     out_kv_len_before = nullptr);
    void runMultiBatchDecodeScenario(int seed_mode, bool use_mtp_hidden_buffer = false);

    GptModelOutputs createRandomGptModelOutputs(size_t token_num, size_t vocab_size, size_t hidden_size) {
        auto output              = GptModelOutputs{};
        output.logits            = torch::rand({(int64_t)token_num, (int64_t)vocab_size}, torch::kFloat32);
        output.all_hidden_states = torch::rand({(int64_t)token_num, (int64_t)hidden_size}, torch::kFloat32);
        return output;
    }
};

#if USING_CUDA
TEST_F(MtpExecutorTest, LinearReplayGatherPreservesCancelledBatchRows) {
    auto linear      = test::makeLinearSpec("linear", 16, TYPE_FP16, 1, 1);
    auto full        = test::makeMhaSpec("full", 16, TYPE_FP16, 1, 1);
    auto config      = test::makeSingleLayerCacheConfig(linear, CacheGroupType::LINEAR, 16);
    config.layer_num = 2;
    config.fromGroupedSpecs(
        {linear, full}, {{0}, {1}}, {CacheGroupType::LINEAR, CacheGroupType::FULL}, {"linear", "full"});
    auto draft = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 16);
    config.mtp_sub_configs.push_back(config.mergeMTPModule(draft, 0, config.layer_num));
    config.finalizeBlockNums(16, RuntimeConfig{});
    const auto linear_group_id = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay       = LinearReplayPlan::create({linear_group_id}, 2, 4, {1, 1}, {1, 1}, false, TYPE_FP16, 1);

    MtpExecutorTestConfig test_config;
    test_config.num_layers                    = 2;
    test_config.gen_num_per_cycle             = 3;
    auto  components                          = createMtpExecutorComponents(test_config, &config);
    auto* executor                            = components.executor.get();
    components.resource_context.cache_manager = executor->cache_manager_;
    std::list<GenerateStreamPtr> batch;
    for (int i = 0; i < 2; ++i) {
        auto stream = createDecodeStream(
            components.model_config,
            components.runtime_config,
            components.resource_context,
            {0, 1},
            {torch::tensor({2}, torch::kInt32).reshape({1, 1}), 1, torch::tensor({3}, torch::kInt32)});
        stream->generate_status_->status = StreamState::RUNNING;
        ASSERT_TRUE(stream->initKVBlock().ok());
        ASSERT_TRUE(stream->streamCacheResource().incrKVBlock().ok());
        batch.push_back(stream);
    }
    StreamGroups streams(batch);
    const auto   cancelled = batch.front();
    const auto   active    = batch.back();
    cancelled->reportError(ErrorCode::CANCELLED, "cancel after batch rows are fixed");

    std::vector<int32_t> ids;
    for (const auto& group : config.groups()) {
        for (const auto& stream : batch) {
            ids.push_back(stream->streamCacheResource().kvCache().blocks(0, group.tag).at(0));
        }
    }
    const auto     cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    TensorHolder   holder;
    GptModelInputs input;
    input.kv_cache_group_tags      = config.groupTags();
    input.kv_cache_kernel_block_id = torch::tensor(ids, cuda_i32).reshape({2, 2, 1});
    std::vector<GenerateStream::LinearReplayRound> rounds;
    const auto                                     status =
        executor->batch_stream_processor_->gatherLinearReplayInputs(streams, config, input, holder, rounds);
    ASSERT_TRUE(status.ok()) << status;
    ASSERT_EQ(rounds.size(), 2);
    auto slots = input.linear_replay->slot_ids.cpu();
    EXPECT_EQ(slots[0].item<int32_t>(), rounds[0].lease->slot_id);
    EXPECT_EQ(slots[1].item<int32_t>(), rounds[1].lease->slot_id);
    EXPECT_NE(rounds[0].lease->slot_id, rounds[1].lease->slot_id);
    EXPECT_EQ(input.linear_replay->history_log_banks.count_nonzero().item<int64_t>(), 0);

    executor->publishLinearReplayWindows(streams, *input.linear_replay, rounds, torch::ones({2}, cuda_i32));
    EXPECT_EQ(cancelled->streamCacheResource().linear_replay_.window, nullptr);
    ASSERT_NE(active->streamCacheResource().linear_replay_.window, nullptr);
    EXPECT_EQ(active->streamCacheResource().linear_replay_.window->lease, rounds[1].lease);
    EXPECT_EQ(active->streamCacheResource().linear_replay_.window->produced_log_bank, 1);

    const auto                 previous_length = active->seqLength();
    const StreamSpecUpdateInfo update{
        torch::tensor({3}, torch::kInt32).reshape({1, 1}), 1, torch::tensor({3}, torch::kInt32)};
    cancelled->specUpdate(update);
    active->specUpdate(update);
    EXPECT_EQ(cancelled->seqLength(), previous_length);
    EXPECT_EQ(active->seqLength(), previous_length + 1);
    EXPECT_EQ(cancelled->statusInfo().code(), ErrorCode::CANCELLED);
}

TEST_F(MtpExecutorTest, LinearReplayAsyncDispatchPreservesAcceptedWindowAndPageTable) {
    auto linear      = test::makeLinearSpec("linear", 16, TYPE_FP16, 1, 1);
    auto full        = test::makeMhaSpec("full", 16, TYPE_FP16, 1, 1);
    auto config      = test::makeSingleLayerCacheConfig(linear, CacheGroupType::LINEAR, 16);
    config.layer_num = 2;
    config.fromGroupedSpecs(
        {linear, full}, {{0}, {1}}, {CacheGroupType::LINEAR, CacheGroupType::FULL}, {"linear", "full"});
    auto draft = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 16);
    config.mtp_sub_configs.push_back(config.mergeMTPModule(draft, 0, config.layer_num));
    config.finalizeBlockNums(16, RuntimeConfig{});
    const auto linear_group_id = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay       = LinearReplayPlan::create({linear_group_id}, 1, 4, {1, 1}, {1, 1}, false, TYPE_FP16, 1);

    MtpExecutorTestConfig test_config;
    test_config.num_layers                    = 2;
    test_config.gen_num_per_cycle             = 3;
    auto  components                          = createMtpExecutorComponents(test_config, &config);
    auto* executor                            = components.executor.get();
    components.resource_context.cache_manager = executor->cache_manager_;
    auto stream =
        createDecodeStream(components.model_config,
                           components.runtime_config,
                           components.resource_context,
                           {0, 1},
                           {torch::tensor({2}, torch::kInt32).reshape({1, 1}), 1, torch::tensor({3}, torch::kInt32)});
    stream->generate_status_->status = StreamState::RUNNING;
    stream->setIsContextStream(false);
    stream->setContextPositionIds(torch::tensor({0, 1}, torch::kInt32));
    ASSERT_TRUE(stream->initKVBlock().ok());
    ASSERT_TRUE(stream->streamCacheResource().incrKVBlock().ok());

    const auto           cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    std::vector<int32_t> ids;
    for (const auto& group : config.groups()) {
        ids.push_back(stream->streamCacheResource().kvCache().blocks(0, group.tag).at(0));
    }
    auto           table = torch::tensor(ids, cuda_i32).reshape({2, 1, 1});
    StreamGroups   streams({stream});
    TensorHolder   holder;
    GptModelInputs input;
    input.kv_cache_group_tags      = config.groupTags();
    input.kv_cache_kernel_block_id = table;
    std::vector<GenerateStream::LinearReplayRound> rounds;
    ASSERT_TRUE(
        executor->batch_stream_processor_->gatherLinearReplayInputs(streams, config, input, holder, rounds).ok());

    spec::SpeculativeSamplerOutput accepted;
    accepted.accept_len        = torch::tensor({3}, cuda_i32);
    accepted.accept_tokens     = torch::tensor({1, 2, 3, 0}, cuda_i32).reshape({1, 4});
    accepted.accept_len_cpu    = accepted.accept_len.to(torch::kCPU, true);
    accepted.accept_tokens_cpu = accepted.accept_tokens.to(torch::kCPU, true);
    accepted.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
    MergedOutput draft_output;
    draft_output.sampler_output.token_ids       = torch::tensor({3}, cuda_i32).reshape({1, 1});
    draft_output.sampler_output.all_probs       = torch::ones({1, 4}, table.options().dtype(torch::kFloat32));
    draft_output.model_output.all_hidden_states = torch::zeros({4, 2}, draft_output.sampler_output.all_probs.options());
    auto ready                                  = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    ready->record(cuda_graph::graphGetCurrentStream());
    const auto  verify_positions   = torch::arange(2, 6, cuda_i32);
    auto        next_device_states = executor->prepareDecodeDeviceStates(
        streams, accepted, verify_positions, table, table, draft_output, nullptr);
    const char* stream_async = std::getenv("RTP_LLM_STREAM_ASYNC");
    if (stream_async && std::string(stream_async) == "1") {
        ASSERT_TRUE(executor->useStreamAsync());
        ASSERT_TRUE(executor
                        ->dispatchDecodeOutput(streams,
                                               {stream},
                                               accepted,
                                               verify_positions,
                                               draft_output.model_output,
                                               draft_output.sampler_output,
                                               input.linear_replay,
                                               rounds,
                                               ready,
                                               std::move(next_device_states),
                                               nullptr,
                                               {},
                                               {},
                                               ready)
                        .ok());
    } else {
        ASSERT_TRUE(executor
                        ->dispatchDecodeAsync(streams,
                                              accepted,
                                              draft_output,
                                              input.linear_replay,
                                              rounds,
                                              ready,
                                              std::move(next_device_states),
                                              {},
                                              {},
                                              ready)
                        .ok());
    }

    EXPECT_FALSE(stream->getNextPositionIdsGpu().defined());
    auto next_round = stream->prepareLinearReplayRound();
    ASSERT_TRUE(next_round.ok());
    ASSERT_NE(next_round->previous_window, nullptr);
    EXPECT_NE(next_round->previous_window->accept_len_gpu.data_ptr(), accepted.accept_len.data_ptr());
    EXPECT_EQ(next_round->historyLogBank(), 1);
    const char* async_prepare = std::getenv("RTP_LLM_MTP_ASYNC_PREPARE");
    EXPECT_EQ(executor->useAsyncPrepare(), async_prepare != nullptr && std::string(async_prepare) == "1");
    if (executor->useAsyncPrepare()) {
        auto prepare_input               = input;
        prepare_input.combo_tokens       = torch::zeros({1}, cuda_i32);
        prepare_input.input_lengths      = torch::ones({1}, cuda_i32);
        prepare_input.prefix_lengths     = torch::full({1}, 2, cuda_i32);
        prepare_input.sequence_lengths   = torch::full({1}, 3, cuda_i32);
        prepare_input.combo_position_ids = torch::full({1}, 7, cuda_i32);
        const auto    expected_replay    = *input.linear_replay;
        bool          saw_prepare        = false;
        torch::Tensor prepared_positions;
        auto*         target_model       = components.fake_target_model.get();
        components.fake_target_model->setInputObserver([&](const GptModelInputs& prepared) {
            saw_prepare        = true;
            prepared_positions = prepared.combo_position_ids;
            EXPECT_TRUE(prepared.is_target_verify);
            ASSERT_TRUE(prepared.linear_replay.has_value());
            const auto expected = expected_replay.tensors();
            const auto actual   = prepared.linear_replay->tensors();
            for (size_t i = 0; i < expected.size(); ++i)
                EXPECT_EQ(actual[i]->data_ptr(), expected[i]->data_ptr());
            EXPECT_EQ(prepared.kv_cache_kernel_block_id.data_ptr(), table.data_ptr());
            EXPECT_EQ(prepared.combo_tokens.numel(), 4);
        });
        executor->setTargetModel(std::move(components.fake_target_model));
        executor->launchTargetVerifyPrepareAsync(prepare_input, 1);
        executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
        EXPECT_TRUE(saw_prepare);
        EXPECT_EQ((std::vector<int>{7, 8, 9, 10}), toVec<int>(prepared_positions));
        EXPECT_EQ(prepare_input.combo_position_ids.item<int32_t>(), 7);

        saw_prepare                      = false;
        prepared_positions               = torch::Tensor();
        prepare_input.combo_position_ids = torch::Tensor();
        executor->launchTargetVerifyPrepareAsync(prepare_input, 1);
        prepare_input.linear_replay.reset();
        executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
        EXPECT_TRUE(saw_prepare);
        EXPECT_FALSE(prepared_positions.defined());
        target_model->setInputObserver({});
    }
    executor->spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(stream->seqLength(), 6);

    // Simulate the sampler and verify buffers being reused in the next round.
    accepted.accept_len.fill_(1);
    input.linear_replay->anchor_processed_lengths.fill_(99);
    input.linear_replay->active_block_ids.fill_(-1);
    GptModelInputs next_input;
    next_input.kv_cache_group_tags      = input.kv_cache_group_tags;
    next_input.kv_cache_kernel_block_id = table;
    std::vector<GenerateStream::LinearReplayRound> next_rounds;
    ASSERT_TRUE(
        executor->batch_stream_processor_->gatherLinearReplayInputs(streams, config, next_input, holder, next_rounds)
            .ok());
    EXPECT_EQ(next_input.linear_replay->prev_accept_lengths.cpu().item<int32_t>(), 3);
    EXPECT_EQ(next_input.linear_replay->history_log_banks.cpu().item<int32_t>(), 1);
    EXPECT_EQ(next_input.linear_replay->anchor_processed_lengths.cpu().item<int32_t>(), 5);
    EXPECT_EQ(next_input.linear_replay->state_read_block_ids.cpu()[linear_group_id][0].item<int32_t>(),
              ids.at(linear_group_id));

    if (executor->useDeviceInput()) {
        const auto state = stream->getMtpAsyncDeviceState();
        ASSERT_TRUE(GenerateStream::hasMtpCacheSnapshot(state));
        EXPECT_TRUE(torch::equal(state.next_kv_cache_block_id_gpu.cpu(), table.cpu()));
        EXPECT_TRUE(torch::equal(state.next_kv_cache_kernel_block_id_gpu.cpu(), table.cpu()));
    }
}

TEST_F(MtpExecutorTest, LinearReplayTargetAnchorUsesDeviceStateOrHostFallback) {
    for (const bool has_device_state : {true, false}) {
        SCOPED_TRACE(has_device_state);
        MtpExecutorTestConfig config;
        config.gen_num_per_cycle = 2;
        auto  components         = createMtpExecutorComponents(config);
        auto* executor           = components.executor.get();
        if (!executor->useAsyncPrepare() || (!executor->useStreamAsync() && !executor->useAsyncDeviceState())) {
            GTEST_SKIP() << "Run with the mtp_linear_replay_async_test environment";
        }
        const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        auto       stream   = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        auto sp_output    = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_output->tokens = torch::tensor({has_device_state ? 99 : 37, 1}, torch::kInt32).reshape({1, 2});
        stream->setSPOutputBuffer(sp_output);
        if (has_device_state) {
            GenerateStream::MtpAsyncDeviceState state;
            state.accept_tokens_gpu = torch::tensor({11, 37, 41}, cuda_i32).reshape({1, 3});
            state.accept_len_gpu    = torch::tensor({2}, cuda_i32);
            stream->setMtpAsyncDeviceState(state);
        }

        GptModelInputs input;
        input.combo_tokens      = torch::ones({1}, cuda_i32);
        input.input_lengths     = torch::ones({1}, cuda_i32);
        input.sequence_lengths  = torch::full({1}, 3, cuda_i32);
        input.lm_output_indexes = torch::zeros({1}, cuda_i32);
        executor->setTargetModel(std::move(components.fake_target_model));

        auto output = createRandomGptModelOutputs(1, 4, 2);
        components.fake_draft_model->setSkipInputCheck(true);
        components.fake_draft_model->setOutputs({output});
        spec::FastTopKSamplerOutput sampled;
        sampled.token_ids = torch::tensor({2}, cuda_i32).reshape({1, 1});
        sampled.all_probs = torch::ones({1, 4}, cuda_i32.dtype(torch::kFloat32));
        components.fake_fast_topk_sampler->setInputs({output.logits});
        components.fake_fast_topk_sampler->setOutputs({sampled});
        executor->setDraftModel(std::move(components.fake_draft_model));
        executor->setFastTopKSampler(std::move(components.fake_fast_topk_sampler));

        auto          verify_geometry = executor->launchTargetVerifyPrepareAsync(input, 1);
        torch::Tensor tokens;
        int64_t       forward_us = 0;
        executor->draftModelDecode(
            input, StreamGroups({stream}), tokens, forward_us, verify_geometry ? &*verify_geometry : nullptr);
        EXPECT_EQ(toVec<int32_t>(input.combo_tokens), (std::vector<int32_t>{37, 1, 2}));
        executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    }
}
#endif

class MtpCacheStrideTest: public MtpExecutorTest, public ::testing::WithParamInterface<int> {};

TEST_P(MtpCacheStrideTest, ForwardAndPrepareUseSingleGroupStrideOnly) {
    const bool multiple_groups  = GetParam() != 0;
    const bool draft_has_linear = GetParam() == 2;
    auto       make_config      = [](bool with_linear, uint32_t head_size, bool single_layer = false) {
        auto full   = test::makeMhaSpec("full", 4, TYPE_FP16, 1, head_size);
        auto config = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 8);
        if (with_linear) {
            config.layer_num = single_layer ? 1 : 2;
            config.fromGroupedSpecs({test::makeLinearSpec("linear", 4, TYPE_FP16, 1, 1), full},
                                               {{0}, {single_layer ? 0 : 1}},
                                               {CacheGroupType::LINEAR, CacheGroupType::FULL},
                                               {"linear", "full"});
        }
        auto groups = config.topology().groups();
        for (auto& group : groups) {
            if (group.tag == "full") {
                test::setGroupLayout(group, head_size * 16, head_size * 4);  // bytes/physical block/layer
            }
        }
        config.setTopology(std::move(groups), config.topology().layers());
        return config;
    };
    auto target = make_config(multiple_groups, 3);
    auto draft  = make_config(draft_has_linear, 1, true);
    target.mtp_sub_configs.push_back(target.mergeMTPModule(draft, 0, target.layer_num));
    target.finalizeBlockNums(8, RuntimeConfig{});
    if (multiple_groups && !draft_has_linear) {
        EXPECT_TRUE(target.mtp_sub_configs[0]->layerIdsForGroup("linear").empty());
        EXPECT_EQ(target.mtp_sub_configs[0]->groupNums(), 2);  // groups, including placeholder
    }

    auto         components         = createMtpExecutorComponents(MtpExecutorTestConfig{}, &target);
    auto*        executor           = components.executor.get();
    const size_t target_stride      = multiple_groups ? 0 : 48;
    const size_t target_scale       = multiple_groups ? 0 : 12;
    const size_t draft_stride       = multiple_groups ? 0 : 16;
    const size_t draft_scale        = multiple_groups ? 0 : 4;
    bool         saw_target_prepare = false;
    bool         saw_draft_prepare  = false;
    components.fake_target_model->setInputObserver([&](const GptModelInputs& inputs) {
        saw_target_prepare = true;
        EXPECT_EQ(inputs.kv_block_stride_bytes, target_stride);
        EXPECT_EQ(inputs.kv_scale_stride_bytes, target_scale);
    });
    components.fake_draft_prefill_model->setInputObserver([&](const GptModelInputs& inputs) {
        saw_draft_prepare = true;
        EXPECT_TRUE(inputs.is_draft_extend);
        EXPECT_FALSE(inputs.is_target_verify);
        EXPECT_FALSE(inputs.linear_replay.has_value());
        EXPECT_EQ(inputs.kv_block_stride_bytes, draft_stride);
        EXPECT_EQ(inputs.kv_scale_stride_bytes, draft_scale);
    });
    executor->setTargetModel(std::move(components.fake_target_model));
    executor->setDraftPrefillModel(std::move(components.fake_draft_prefill_model));

    const auto     cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GptModelInputs input;
    input.combo_tokens          = torch::zeros({1}, cuda_i32);
    input.input_lengths         = torch::ones({1}, cuda_i32);
    input.prefix_lengths        = torch::ones({1}, cuda_i32);
    input.sequence_lengths      = torch::full({1}, 2, cuda_i32);
    input.kv_block_stride_bytes = 999;
    input.kv_scale_stride_bytes = 777;
    if (executor->useAsyncPrepare()) {
        executor->launchTargetVerifyPrepareAsync(input, 1);
        executor->launchDraftPrefillPrepareAsync(input);
        executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
        executor->draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
        EXPECT_TRUE(saw_target_prepare);
        EXPECT_EQ(saw_draft_prepare,
                  executor->batch_stream_processor_->draftInputLayout() == mtp::DraftInputLayout::FIXED_WIDTH);
        EXPECT_EQ(input.kv_block_stride_bytes, 999u);
        EXPECT_EQ(input.kv_scale_stride_bytes, 777u);
    }

    executor->broadcastPostRejectionInputs(input);
    EXPECT_EQ(input.kv_block_stride_bytes, draft_stride);
    EXPECT_EQ(input.kv_scale_stride_bytes, draft_scale);

    bool saw_proposal = false;
    components.fake_draft_model->setInputObserver([&](const GptModelInputs& inputs) {
        saw_proposal = true;
        EXPECT_EQ(inputs.kv_block_stride_bytes, draft_stride);
        EXPECT_EQ(inputs.kv_scale_stride_bytes, draft_scale);
    });
    components.fake_draft_model->setInputs({input});
    components.fake_draft_model->setOutputs({GptModelOutputs{}});
    executor->setDraftModel(std::move(components.fake_draft_model));
    input.kv_block_stride_bytes = 999;
    input.kv_scale_stride_bytes = 777;
    // A non-root proposal forwards inputs without entering root-only sampling.
    executor->tp_rank_ = 1;
    StreamGroups          streams(std::list<GenerateStreamPtr>{});
    mtp::DSparkRoundState round;
    SamplerOutput         output;
    int64_t               forward_us = 0;
    executor->runDSparkProposal(input, streams, round, output, forward_us);
    EXPECT_TRUE(saw_proposal);
}

INSTANTIATE_TEST_SUITE_P(CacheTopology, MtpCacheStrideTest, ::testing::Values(0, 1, 2));

TEST_F(MtpExecutorTest, MixedCacheSnapshotsPrepareTokensLengthsAndPositionsWithoutWaiting) {
    const char* previous = std::getenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
    struct EnvGuard {
        std::optional<std::string> previous;
        ~EnvGuard() {
            if (previous)
                setenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE", previous->c_str(), 1);
            else
                unsetenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
        }
    } env_guard{previous ? std::optional<std::string>(previous) : std::nullopt};
    setenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1", 1);
    for (int width : {1, 3}) {
        SCOPED_TRACE(width);
        MtpExecutorTestConfig config;
        config.gen_num_per_cycle = width;
        auto components          = createMtpExecutorComponents(config);
        auto initial             = StreamSpecUpdateInfo{torch::tensor({{3}}, torch::kInt32),
                                            1,
                                            torch::tensor({2}, torch::kInt32),
                                            torch::ones({1, 2}),
                                            torch::ones({1, 4})};
        auto steady              = createDecodeStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1, 2}, initial);
        auto fresh = createDecodeStream(
            components.model_config, components.runtime_config, components.resource_context, {1, 2}, initial);
        const auto&                         cache = components.executor->cache_manager_->cacheConfig();
        GenerateStream::MtpAsyncDeviceState state;
        state.next_kv_cache_block_id_gpu =
            torch::ones({cache.groupNums(), 1, 2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        state.next_kv_cache_kernel_block_id_gpu = state.next_kv_cache_block_id_gpu.clone();
        state.accept_tokens_gpu                 = torch::tensor({{1, 3}}, torch::kInt32).cuda();
        state.accept_len_gpu                    = torch::tensor({2}, torch::kInt32).cuda();
        state.next_seq_len_gpu                  = torch::tensor({6}, torch::kInt32).cuda();
        state.propose_tokens_gpu                = torch::tensor({{1}}, torch::kInt32).cuda();
        state.last_hidden_states_gpu            = torch::ones({1, 2}).cuda();
        steady->setMtpAsyncDeviceState(std::move(state));
        steady->incPendingAsyncBookkeeping();
        struct PendingGuard {
            GenerateStreamPtr stream;
            ~PendingGuard() {
                stream->decPendingAsyncBookkeepingAndMaybeRelease();
            }
        } pending{steady};
        auto model_config                    = components.model_config;
        model_config.has_positional_encoding = true;
        SpeculativeExecutionConfig speculative;
        speculative.gen_num_per_cycle = width;
        MtpBatchStreamProcessor processor(
            model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, cache, speculative, false);
        TensorHolder holder;
        // There is no worker to finish this counter: an added fallback wait
        // would deadlock instead of consuming the immutable snapshot.
        components.executor->waitPreviousBookkeepingBeforeStreamPreparation({steady, fresh});
        ASSERT_TRUE(steady->hasPendingAsyncBookkeeping());
        ASSERT_TRUE(steady->hasMtpCacheSnapshot());
        auto input = processor.gatherDecodeModelInput(StreamGroups({steady, fresh}), holder);
        ASSERT_TRUE(input.ok());
        if (width == 1) {
            processor.prepareOneStepSpecDecodeModelInput(StreamGroups({steady, fresh}), *input, holder);
            EXPECT_EQ((std::vector<int>{3, 1, 3, 2}), toVec<int>(input->combo_tokens));
            EXPECT_EQ((std::vector<int>{5, 6, 2, 3}), toVec<int>(input->combo_position_ids));
        } else {
            processor.prepareDecodeDraftModelInput(StreamGroups({steady, fresh}), *input, holder);
            EXPECT_EQ((std::vector<int>{1, 2}), toVec<int>(input->combo_tokens));
            EXPECT_EQ((std::vector<int>{5, 2}), toVec<int>(input->combo_position_ids));
        }
        EXPECT_EQ((std::vector<int>{5, 2}), toVec<int>(input->prefix_lengths));
        EXPECT_TRUE(steady->hasPendingAsyncBookkeeping());
        fresh->incPendingAsyncBookkeeping();
        EXPECT_THROW(processor.expandTargetVerifyPositionIds(StreamGroups({fresh}), *input), std::runtime_error);
        fresh->decPendingAsyncBookkeepingAndMaybeRelease();
    }
}

TEST_F(MtpExecutorTest, testMtpConstructorRejectsMissingProposal) {
    EngineInitParams params;
    params.model_id                    = 0;
    params.sp_config.gen_num_per_cycle = 3;
    std::unique_ptr<ProposeModelEngineInitParams> proposal;

    for (const auto role : {RoleType::PREFILL, RoleType::DECODE, RoleType::PDFUSION}) {
        params.parallelism_config.role_type = role;
        params.pd_sep_config.role_type      = role;
        for (const auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
            params.sp_config.type = type;
            for (const bool warm_up : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "role=" << static_cast<int>(role)
                                                  << " type=" << static_cast<int>(type) << " warm_up=" << warm_up);
                try {
                    MtpExecutor executor(params, proposal, nullptr, 1, warm_up);
                    FAIL() << "MtpExecutor without a proposer must fail construction";
                } catch (const std::exception& error) {
                    EXPECT_NE(std::string(error.what()).find("MtpExecutor requires local proposal parameters"),
                              std::string::npos)
                        << error.what();
                }
            }
        }
    }
}

// The recorder singleton is process-wide: constructing an MtpExecutor without
// enable_batch_record first would leave it Disabled for the whole binary, so
// this runs as a death test to own a fresh process (RecordingEngineTest pattern).
TEST_F(MtpExecutorTest, CtorPublishesSpMetadata) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    ASSERT_EXIT(
        {
            char directory[] = "/tmp/rtp-mtp-record-ctor-XXXXXX";
            ASSERT_NE(mkdtemp(directory), nullptr);
            setenv("LOG_PATH", directory, 1);
            MtpExecutorTestConfig test_config;
            test_config.enable_batch_record = true;
            test_config.gen_num_per_cycle   = 2;
            auto components                 = createMtpExecutorComponents(test_config);
            ExecutionRecorder::instance().close();
            bool        manifest_found = false;
            std::string manifest;
            for (const auto& entry : std::filesystem::directory_iterator(std::string(directory) + "/batch_record")) {
                if (entry.path().filename().string().rfind("owner-", 0) == 0) {
                    std::ifstream in(entry.path() / "manifest.json");
                    std::string   content((std::istreambuf_iterator<char>(in)), {});
                    if (content.find("\"scope\":\"mtp_executor\"") != std::string::npos) {
                        manifest_found = true;
                        manifest       = content;
                    }
                }
            }
            ASSERT_TRUE(manifest_found) << "no mtp_executor manifest under " << directory;
            for (const auto* field : {"cache_block_tokens", "cache_groups", "cache_config"}) {
                EXPECT_NE(manifest.find(std::string("\"") + field + "\":"), std::string::npos) << manifest;
            }
            EXPECT_NE(manifest.find("\"sp_type\":\"mtp\""), std::string::npos) << manifest;
            EXPECT_NE(manifest.find("\"propose_step\":2"), std::string::npos) << manifest;
            EXPECT_NE(manifest.find("\"is_dspark\":false"), std::string::npos) << manifest;
            EXPECT_NE(manifest.find("\"decode_filter_policy\":\"sp_verify_step_sampling\""), std::string::npos)
                << manifest;
            _exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

// Snapshot-anomaly containment: a gather path that skips the CPU length
// snapshot must fail the recording only (warning + dropped record), never the
// serving step — mirroring NormalExecutor's try/catch contract. Runs as a
// death test for process-wide singleton isolation.
class SnapshotFaultProcessor: public MtpBatchStreamProcessor {
public:
    using MtpBatchStreamProcessor::MtpBatchStreamProcessor;
    absl::StatusOr<GptModelInputs>
    gatherModelInput(const StreamGroups& stream_groups, TensorHolder& host_holder, bool record_lengths) const override {
        (void)record_lengths;  // Drop the flag: simulate a snapshot-less gather.
        return NormalBatchStreamProcessor::gatherModelInput(stream_groups, host_holder, false);
    }
};

void MtpExecutorTest::runSnapshotFaultScenario(const char* directory) {
    setenv("LOG_PATH", directory, 1);
    MtpExecutorTestConfig test_config;
    test_config.enable_batch_record = true;
    auto components                 = createMtpExecutorComponents(test_config);
    // Minimal single-request prefill data, mirroring the batch scenario.
    GenerateStreamPtr stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});
    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3}, torch::kInt32);
    target_output.logits           = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f}).reshape({1, 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f}).reshape({4, 2});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});
    auto draft_input               = GptModelInputs{};
    auto draft_output              = GptModelOutputs{};
    draft_input.combo_tokens       = torch::tensor({1, 2, 3, 1}, torch::kInt32);
    draft_input.input_lengths      = torch::tensor({4}, torch::kInt32);
    draft_input.prefix_lengths     = torch::tensor({0}, torch::kInt32);
    draft_input.lm_output_indexes  = torch::tensor({3}, torch::kInt32);
    draft_input.last_hidden_states = target_output.all_hidden_states;
    draft_output.logits            = torch::tensor({0.5f, 0.6f, 0.7f, 0.8f}).reshape({1, 4});
    draft_output.all_hidden_states =
        torch::tensor({0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f, 0.17f, 0.18f}).reshape({4, 2});
    components.fake_draft_model->setInputs({draft_input});
    components.fake_draft_model->setOutputs({draft_output});
    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1}, torch::kInt32).reshape({1, 1})};
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});
    const auto topk_probs = torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4});
    const auto topk_ids   = torch::tensor({2}, torch::kInt32).reshape({1, 1});
    const auto fast_topk  = spec::FastTopKSamplerOutput{topk_probs, topk_ids};
    components.fake_fast_topk_sampler->setInputs({draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({fast_topk});
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));
    components.executor->setBatchProcessor(
        std::make_unique<SnapshotFaultProcessor>(components.model_config,
                                                 PDSepConfig{},
                                                 ProfilingDebugLoggingConfig{},
                                                 components.resource_context.cache_manager->cacheConfig(),
                                                 SpeculativeExecutionConfig{},
                                                 false));
    bool step_ok = false;
    try {
        const auto status = components.executor->process(ScheduleOutput{{stream}});
        step_ok           = status.ok() && !stream->hasError();
    } catch (...) {}
    ExecutionRecorder::instance().close();
    if (!step_ok) {
        fprintf(stderr, "snapshot fault must not fail the serving step\n");
        _exit(1);
    }
    _exit(0);
}

TEST_F(MtpExecutorTest, SnapshotFaultDoesNotFailServingStep) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    char directory[]                        = "/tmp/rtp-mtp-record-fault-XXXXXX";
    ASSERT_NE(mkdtemp(directory), nullptr);
    ASSERT_EXIT(runSnapshotFaultScenario(directory), ::testing::ExitedWithCode(0), "");
}

TEST_F(MtpExecutorTest, testMtpConstructorRejectsZeroProposalWidth) {
    MtpExecutorTestConfig test_config;
    test_config.sp_type           = SP_TYPE_MTP;
    test_config.gen_num_per_cycle = 0;

    try {
        (void)createMtpExecutorComponents(test_config);
        FAIL() << "expected ordinary MTP construction to reject zero proposal width";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("proposal width/gen_num_per_cycle must be positive"), std::string::npos);
    }
}

void MtpExecutorTest::runSingleBatchPrefillScenario(bool                         simulate_cp_mutation,
                                                    bool                         with_cp_hidden_buffers,
                                                    const MtpExecutorTestConfig* config_override,
                                                    MtpExecutorComponents*       out,
                                                    std::optional<bool>          capture_hidden_states) {
    MtpExecutorTestConfig test_config;
    if (config_override) {
        test_config = *config_override;
    }
    test_config.gen_num_per_cycle = 4;
    test_config.enable_hidden_state_capture = capture_hidden_states.has_value();
    auto components               = createMtpExecutorComponents(test_config);
    if (simulate_cp_mutation) {
        components.executor->parallelism_config_.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    }
    int profile_starts   = 0;
    int profile_finishes = 0;
    components.executor->setModelForwardCallbacks([&]() { ++profile_starts; }, [&]() { ++profile_finishes; });
    ASSERT_TRUE(components.executor->process({}).ok());
    EXPECT_EQ(profile_starts, 0);
    EXPECT_EQ(profile_finishes, 0);

    size_t batch_size = 1;

    // Create context stream
    GenerateStreamPtr stream1 = createContextStream(components.model_config,
                                                    components.runtime_config,
                                                    components.resource_context,
                                                    {0, 1, 2, 3},
                                                    -1,
                                                    capture_hidden_states.value_or(false));
    EXPECT_EQ(stream1->generateConfig()->capture_hidden_states, capture_hidden_states.value_or(false));
    EXPECT_EQ(stream1->generateConfig()->reuse_cache, !capture_hidden_states.value_or(false));
    if (capture_hidden_states.value_or(false)) {
        EXPECT_FALSE(stream1->reuseCache());
        EXPECT_TRUE(stream1->isHiddenStateCaptureCandidate());
    }
    if (simulate_cp_mutation) {
        stream1->generateConfig()->max_new_tokens = 8;
        components.fake_target_model->setPostForwardInputMutation(torch::tensor({0, 1}, torch::kInt32),
                                                                  torch::tensor({2}, torch::kInt32));
    }

    // set fake model outputs
    auto target_input  = GptModelInputs{};
    auto target_output = GptModelOutputs{};

    // set fake target model inputs
    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3}, torch::kInt32);
    target_input.capture_hidden_states = capture_hidden_states.value_or(false);
    target_output.logits           = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f}).reshape({(int64_t)batch_size, 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f}).reshape({4, 2});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    // set fake draft model outputs
    auto draft_input               = GptModelInputs{};
    auto draft_output              = GptModelOutputs{};
    draft_input.combo_tokens       = torch::tensor({1, 2, 3, 1}, torch::kInt32);
    draft_input.input_lengths      = torch::tensor({4}, torch::kInt32);
    draft_input.prefix_lengths     = torch::tensor({0}, torch::kInt32);
    draft_input.lm_output_indexes  = torch::tensor({3}, torch::kInt32);
    draft_input.last_hidden_states = target_output.all_hidden_states;
    draft_output.logits            = torch::tensor({0.5f, 0.6f, 0.7f, 0.8f}).reshape({(int64_t)batch_size, 4});
    draft_output.all_hidden_states =
        torch::tensor({0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f, 0.17f, 0.18f}).reshape({4, 2});
    if (simulate_cp_mutation && with_cp_hidden_buffers) {
        // Global token geometry is restored, but hidden rows stay CP-local.
        draft_input.last_hidden_states = target_output.all_hidden_states.narrow(0, 0, 2);
        components.fake_target_model->setMtpTargetHiddenStates(draft_input.last_hidden_states);
        components.fake_draft_model->setMtpLastHiddenStates(draft_output.all_hidden_states.narrow(0, 3, 1).clone());
        draft_output.all_hidden_states = draft_output.all_hidden_states.narrow(0, 0, 2);
        EXPECT_TRUE(components.fake_target_model->hasMtpTargetHiddenBuffer());
        EXPECT_EQ(draft_input.last_hidden_states.size(0), 2);
        EXPECT_EQ(draft_output.all_hidden_states.size(0), 2);
    }
    if (!simulate_cp_mutation) {
        // Draft prefill uses the output's own row count. The public MTP hidden
        // tensor must replace the ordinary hidden states without requiring an
        // explicit row count from the caller.
        draft_output.mtp_target_hidden_states =
            torch::tensor({0.21f, 0.22f, 0.23f, 0.24f, 0.25f, 0.26f, 0.27f, 0.28f}).reshape({4, 2});
    }

    components.fake_draft_model->setInputs({draft_input});
    components.fake_draft_model->setOutputs({draft_output});

    // set fake sampler outputs
    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1}, torch::kInt32).reshape({(int64_t)batch_size, 1})};
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    // set fake fast topk sampler outputs
    auto fast_topk_sampler_output =
        spec::FastTopKSamplerOutput{torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({(int64_t)batch_size, 4}),
                                    torch::tensor({2}, torch::kInt32).reshape({(int64_t)batch_size, 1})};
    components.fake_fast_topk_sampler->setInputs({draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({fast_topk_sampler_output});

    auto* target_model        = components.fake_target_model.get();
    auto* draft_model         = components.fake_draft_model.get();
    auto* draft_sampler       = components.fake_fast_topk_sampler.get();
    auto* speculative_sampler = components.fake_speculative_sampler.get();
    auto* target_sampler      = components.fake_sampler.get();

    // Replace models with fake models
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    if (capture_hidden_states.has_value()) {
        // Even a preset reservation cannot opt an ordinary request into capture.
        target_model->setCaptureAdmission(std::make_shared<HiddenStateCaptureReservation>([]() noexcept {}));
        auto reservation =
            components.executor->tryReserveHiddenStateCapture(stream1->streamId(), stream1->inputLength());
        ASSERT_TRUE(reservation.ok());
        ASSERT_NE(reservation.value(), nullptr);
        stream1->setHiddenStateCaptureReservation(std::move(reservation.value()));
    }
    if (simulate_cp_mutation && !with_cp_hidden_buffers) {
        EXPECT_FALSE(target_model->hasMtpTargetHiddenBuffer());
        try {
            (void)components.executor->process(ScheduleOutput{{stream1}});
            FAIL() << "expected CP prefill to reject a missing draft last-hidden buffer";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find("CP MTP draft last-hidden buffer must contain per-request rows"),
                      std::string::npos);
        }
        if (out) {
            *out = std::move(components);
        }
        return;
    }

    // Verify executor was created successfully
    auto status = components.executor->process(ScheduleOutput{{stream1}});
    ASSERT_TRUE(status.ok());
    if (simulate_cp_mutation) {
        EXPECT_FALSE(stream1->hasError());
    }
    // PDFUSION runs prefill followed by an idle decode phase here: count one
    // real work step, with balanced callbacks, rather than both phases.
    EXPECT_EQ(profile_starts, 1);
    EXPECT_EQ(profile_finishes, 1);

    // check stream result
    checkOutput(stream1,
                {0, 1, 2, 3, 1},
                {1, 2},
                {0.0, 0.0, 1.0, 0.0},
                simulate_cp_mutation ? std::vector<float>{0.17, 0.18} : std::vector<float>{0.27, 0.28});
    EXPECT_EQ(target_model->forwardCount(), 1);
    EXPECT_EQ(draft_model->forwardCount(), 1);
    EXPECT_EQ(draft_sampler->forwardCount(), 1);
    EXPECT_EQ(speculative_sampler->forwardCount(), 0);
    EXPECT_EQ(target_sampler->forwardCount(), 1);
    EXPECT_EQ(target_model->capturedRequests(),
              capture_hidden_states.value_or(false) ? (vector<pair<int64_t, int64_t>>{{stream1->streamId(), 4}}) :
                                                      (vector<pair<int64_t, int64_t>>{}));
    EXPECT_TRUE(draft_model->capturedRequests().empty());
    EXPECT_TRUE(draft_model->captureReservationAttempts().empty());
    if (out) {
        *out = std::move(components);
    }
}

// Stop at the first draft forward: the regression concerns the real decodeStep
// caller's TP input construction, before proposal sampling or target execution.
struct TpProposalReached {};

TEST_F(MtpExecutorTest, DISABLED_BlockDraftTpReceiver) {
    const auto rank_env = std::getenv("RTP_MTP_PROPOSAL_TEST_RANK");
    const auto base_env = std::getenv("RTP_MTP_PROPOSAL_TEST_BASE");
    ASSERT_NE(rank_env, nullptr);
    ASSERT_NE(base_env, nullptr);
    ::alarm(90);
    const int rank        = std::atoi(rank_env);
    auto&     broadcaster = CpuTpBroadcaster::instance();
    broadcaster.initialize(rank, 2, base_env);
    auto cleanup = std::shared_ptr<void>(nullptr, [&](void*) {
        broadcaster.reset();
        ::alarm(0);
    });

    for (const auto sp_type : {SP_TYPE_DSPARK, SP_TYPE_DFLASH}) {
        SCOPED_TRACE(static_cast<int>(sp_type));
        if (rank == 0) {
            // A CPU-only wire peer exercises the real TP serializer without
            // requiring NCCL or a second GPU. The wire carries canonical rows,
            // and the receiver supplies their tags from its local topology.
            GptModelInputs input;
            const int      width           = sp_type == SP_TYPE_DFLASH ? 3 : 2;
            input.combo_tokens             = torch::zeros({width}, torch::kInt32);
            input.input_lengths            = torch::tensor({width}, torch::kInt32);
            input.prefix_lengths           = torch::tensor({4}, torch::kInt32);
            input.sequence_lengths         = torch::empty({0}, torch::kInt32);
            input.lm_output_indexes        = torch::arange(sp_type == SP_TYPE_DFLASH ? 1 : 0, width, torch::kInt32);
            input.kv_cache_group_tags      = {"full", "linear"};
            input.kv_cache_block_id        = torch::tensor({1, 2, 3, 4}, torch::kInt32).reshape({2, 1, 2});
            input.kv_cache_kernel_block_id = torch::tensor({5, 6, 7, 8, 9, 10}, torch::kInt32).reshape({2, 1, 3});
            input.kv_cache_group_types     = torch::tensor(
                {static_cast<int>(CacheGroupType::FULL), static_cast<int>(CacheGroupType::LINEAR)}, torch::kInt32);
            input.kv_cache_update_mapping = torch::tensor({1, 5, 6}, torch::kInt32).reshape({1, 3});
            input.is_target_verify        = true;
            ParallelismConfig parallelism;
            parallelism.tp_size = 2;
            parallelism.tp_rank = 0;
            tpSyncModelInputs(input, parallelism);
            continue;
        }

        auto full        = test::makeMhaSpec("full", 4, TYPE_FP16, 1, 2);
        auto target      = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 8);
        target.layer_num = 2;
        target.fromGroupedSpecs({test::makeLinearSpec("linear", 4, TYPE_FP16, 1, 1), full},
                                {{0}, {1}},
                                {CacheGroupType::LINEAR, CacheGroupType::FULL},
                                {"linear", "full"});
        auto draft = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 8);
        target.mtp_sub_configs.push_back(target.mergeMTPModule(draft, 0, target.layer_num));
        target.finalizeBlockNums(8, RuntimeConfig{});

        MtpExecutorTestConfig config;
        config.sp_type                        = sp_type;
        config.vocab_size_override            = config.vocab_size;
        config.gen_num_per_cycle              = 2;
        config.dspark_mask_token_id           = 0;
        config.role_type                      = sp_type == SP_TYPE_DFLASH ? RoleType::PDFUSION : RoleType::DECODE;
        auto  components                      = createMtpExecutorComponents(config, &target);
        auto* executor                        = components.executor.get();
        executor->tp_rank_                    = 1;
        executor->parallelism_config_.tp_rank = 1;
        executor->parallelism_config_.tp_size = 2;
        bool reached_proposal                 = false;
        components.fake_draft_model->setInputObserver([&](const GptModelInputs& input) {
            reached_proposal = true;
            EXPECT_EQ(input.kv_cache_group_tags, (std::vector<std::string>{"full", "linear"}));
            checkTensorEqual(input.kv_cache_block_id, torch::tensor({1, 2, 3, 4}, torch::kInt32).reshape({2, 1, 2}));
            checkTensorEqual(input.kv_cache_kernel_block_id,
                             torch::tensor({5, 6, 7, 8, 9, 10}, torch::kInt32).reshape({2, 1, 3}));
            checkTensorEqual(
                input.kv_cache_group_types,
                torch::tensor({static_cast<int>(CacheGroupType::FULL), static_cast<int>(CacheGroupType::LINEAR)},
                              torch::kInt32));
            checkTensorEqual(input.kv_cache_update_mapping, torch::tensor({1, 5, 6}, torch::kInt32).reshape({1, 3}));
            throw TpProposalReached{};
        });
        setupFakeModels(executor,
                        std::move(components.fake_target_model),
                        std::move(components.fake_draft_model),
                        std::move(components.fake_fast_topk_sampler),
                        std::move(components.fake_speculative_sampler),
                        std::move(components.fake_sampler));
        MtpMetricsCollector metrics;
        // Real non-root ranks have no streams; metadata must come from their
        // local gather configuration and survive proposal-input construction.
        EXPECT_THROW(executor->decodeStep({}, metrics), TpProposalReached);
        EXPECT_TRUE(reached_proposal);
    }
}

TEST(MtpExecutorTpTest, BlockDraftProposalPreservesReceiverCacheIdentity) {
    const auto        tmpdir  = std::getenv("TMPDIR");
    std::string       pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/mtp_proposal.XXXXXX";
    std::vector<char> temp_path(pattern.begin(), pattern.end());
    temp_path.push_back('\0');
    ASSERT_NE(::mkdtemp(temp_path.data()), nullptr);
    const std::string  base = std::string(temp_path.data()) + "/b";
    std::vector<pid_t> children;
    auto               cleanup  = std::shared_ptr<void>(nullptr, [&](void*) {
        for (const auto pid : children) {
            if (pid > 0) {
                ::kill(pid, SIGKILL);
                while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
            }
        }
        ::unlink((base + "_0.sock").c_str());
        ::rmdir(temp_path.data());
    });
    const auto         deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
    for (int rank = 0; rank < 2; ++rank) {
        std::vector<std::string> env_strings;
        for (char** entry = environ; *entry != nullptr; ++entry) {
            const std::string value(*entry);
            if (value.rfind("GTEST_", 0) != 0 && value.rfind("TEST_PREMATURE_EXIT_FILE=", 0) != 0
                && value.rfind("RTP_MTP_PROPOSAL_TEST_", 0) != 0 && value.rfind("RTP_LLM_DEVICE_INPUT", 0) != 0
                && value.rfind("RTP_LLM_MTP_ASYNC_PREPARE=", 0) != 0 && value.rfind("RTP_LLM_STREAM_ASYNC=", 0) != 0
                && value.rfind("RTP_LLM_MTP_ASYNC_DEVICE_STATE=", 0) != 0
                && value.rfind("RTP_LLM_DROP_BROAD_SYNC=", 0) != 0) {
                env_strings.push_back(value);
            }
        }
        env_strings.insert(env_strings.end(),
                           {"RTP_MTP_PROPOSAL_TEST_RANK=" + std::to_string(rank),
                            "RTP_MTP_PROPOSAL_TEST_BASE=" + base,
                            "RTP_LLM_DEVICE_INPUT=0",
                            "RTP_LLM_DEVICE_INPUT_CHECK=0",
                            "RTP_LLM_MTP_ASYNC_PREPARE=0",
                            "RTP_LLM_STREAM_ASYNC=0",
                            "RTP_LLM_MTP_ASYNC_DEVICE_STATE=0",
                            "RTP_LLM_DROP_BROAD_SYNC=0"});
        std::vector<char*> child_env;
        for (auto& value : env_strings) {
            child_env.push_back(value.data());
        }
        child_env.push_back(nullptr);
        // Re-exec avoids forking a CUDA runtime initialized by earlier tests.
        std::vector<std::string> args = {"/proc/self/exe",
                                         "--gtest_filter=MtpExecutorTest.DISABLED_BlockDraftTpReceiver",
                                         "--gtest_also_run_disabled_tests",
                                         "--gtest_output="};
        std::vector<char*>       child_args;
        for (auto& arg : args) {
            child_args.push_back(arg.data());
        }
        child_args.push_back(nullptr);
        pid_t     pid    = -1;
        const int result = ::posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, child_args.data(), child_env.data());
        ASSERT_EQ(result, 0);
        children.push_back(pid);
    }
    for (auto& pid : children) {
        int   status = 0;
        pid_t waited = 0;
        do {
            waited = ::waitpid(pid, &status, WNOHANG);
            if (waited == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        } while ((waited == 0 || (waited < 0 && errno == EINTR)) && std::chrono::steady_clock::now() < deadline);
        ASSERT_EQ(waited, pid) << "TP proposal child did not finish before the deadline";
        pid = -1;  // Reaped: the cleanup guard must not signal a reused PID.
        EXPECT_TRUE(WIFEXITED(status)) << "TP proposal child failed: " << status;
        if (WIFEXITED(status)) {
            EXPECT_EQ(WEXITSTATUS(status), 0);
        }
    }
}

TEST_F(MtpExecutorTest, DFlashInitializesWithoutMarkovWeights) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DFLASH;
    config.gen_num_per_cycle    = 7;
    config.dspark_mask_token_id = 3;
    auto components             = createMtpExecutorComponents(config);
    EXPECT_TRUE(components.executor->is_block_draft_);
    EXPECT_TRUE(components.executor->is_dflash_);
    EXPECT_FALSE(components.executor->dspark_markov_w1_.defined());
    EXPECT_FALSE(components.executor->dspark_markov_w2_.defined());
    EXPECT_EQ(components.executor->fast_topk_sampler_, nullptr);
}

// Build SpeculativeSamplingParams for direct sampler tests the way production
// gatherSpeculativeSamplingParams does: one stochastic/generator row per stream.
static spec::SpeculativeSamplingParams makeSpecSamplingParams(const std::list<GenerateStreamPtr>& streams) {
    spec::SpeculativeSamplingParams params;
    params.do_sample    = torch::empty({(int64_t)streams.size()}, torch::TensorOptions().dtype(torch::kBool));
    params.force_accept = torch::zeros({(int64_t)streams.size()}, torch::kBool);
    for (const auto& stream : streams) {
        const size_t row                       = params.generators.size();
        params.do_sample.data_ptr<bool>()[row] = stream->generateConfig()->stochastic();
        params.generators.push_back(stream->getGenerator());
    }
    return params;
}

TEST_F(MtpExecutorTest, DFlashExecutorRoutesOneBlockForwardToPlainSampler) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DFLASH;
    config.gen_num_per_cycle    = 7;
    config.vocab_size_override  = config.vocab_size;
    config.dspark_mask_token_id = 3;
    auto components             = createMtpExecutorComponents(config);
    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->top_p = 0.001f;
    StreamGroups streams({stream});

    GptModelInputs input;
    input.combo_tokens      = torch::tensor({1, 3, 3, 3, 3, 3, 3, 3}, torch::kInt32);
    input.input_lengths     = torch::tensor({8}, torch::kInt32);
    input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    input.lm_output_indexes = torch::arange(1, 8, torch::kInt32);
    GptModelOutputs model_output;
    model_output.logits =
        torch::tensor({0.0f, 1.0f, 2.0f, 3.0f}, torch::TensorOptions().device(torch::kCUDA)).repeat({7, 1});
    components.fake_draft_model->setInputs({input});
    components.fake_draft_model->setOutputs({model_output});
    auto* model = components.fake_draft_model.get();
    components.executor->setDraftModel(std::move(components.fake_draft_model));
    mtp::DSparkRoundState state;
    state.anchors = torch::tensor({1}, torch::kInt32);
    SamplerOutput draft;
    int64_t       forward_us = 0;
    components.executor->runDSparkProposal(input, streams, state, draft, forward_us);

    EXPECT_EQ(model->forward_count_, 1);
    EXPECT_TRUE(torch::equal(draft.token_ids.cpu(), torch::full({1, 7}, 3, torch::kInt32)));
    // Nucleus sampling is stochastic even when q has only one surviving token.
    // DSpARK's temperature-only/Markov path cannot satisfy this contract.
    ASSERT_FALSE(draft.token_ids_are_point_mass);
    EXPECT_TRUE(torch::equal(draft.all_probs.cpu(),
                             torch::tensor({0.0f, 0.0f, 0.0f, 1.0f}).reshape({1, 1, 4}).repeat({1, 7, 1})));
}

TEST_F(MtpExecutorTest, DFlashMixedSamplingAndPaddedVocabularyRejection) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DFLASH;
    config.gen_num_per_cycle    = 7;
    config.dspark_mask_token_id = 3;
    auto components             = createMtpExecutorComponents(config);
    auto greedy =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto stochastic =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {2, 3});
    greedy->generateConfig()->do_sample       = false;
    stochastic->generateConfig()->top_k       = 2;
    stochastic->generateConfig()->top_p       = 0.9f;
    stochastic->generateConfig()->temperature = 0.8f;
    const std::list<GenerateStreamPtr> streams{greedy, stochastic};
    auto                               options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    // Artificial lm-head padding dominates the logits but must never be sampled.
    auto logits = torch::full({14, 128}, 1000.0f, options);
    logits.narrow(1, 0, 4).copy_(torch::tensor({0.0f, 1.0f, 2.0f, 3.0f}, options).expand({14, 4}));
    spec::SpeculativeSampler sampler({}, 7);
    auto                     draft = sampler.sampleDFlashDraft(logits, streams, 4);
    ASSERT_FALSE(draft.token_ids_are_point_mass);
    EXPECT_EQ(draft.token_ids.size(0), 2);
    EXPECT_EQ(draft.token_ids.size(1), 7);
    EXPECT_EQ(draft.token_ids.max().item<int32_t>(), 3);
    EXPECT_TRUE(torch::equal(draft.all_probs[0], torch::tensor({0.0f, 0.0f, 0.0f, 1.0f}, options).expand({7, 4})));
    EXPECT_TRUE(torch::allclose(
        draft.all_probs[1],
        spec::dflashDraftProbabilities(logits.narrow(0, 7, 7).narrow(1, 0, 4), *stochastic->generateConfig())));

    SamplerOutput target;
    target.all_probs = torch::zeros({2, 8, 128}, options);
    target.all_probs.narrow(1, 0, 7).narrow(2, 0, 4).copy_(draft.all_probs);
    target.all_probs.select(1, 7).select(1, 1).fill_(1.0f);
    auto target_tokens = torch::ones({2, 8}, options.dtype(torch::kInt32));
    target_tokens.narrow(1, 0, 7).copy_(draft.token_ids);
    target.token_ids = target_tokens.reshape({16, 1});
    // Equal p and q must accept every proposal, including mixed greedy rows.
    auto result = sampler.forward(makeSpecSamplingParams(streams), draft, target);
    EXPECT_TRUE(torch::equal(result.accept_len.cpu(), torch::tensor({8, 8}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(result.accept_tokens.cpu(), target_tokens.cpu()));

    stochastic->generateConfig()->do_sample = false;
    auto point_mass                         = sampler.sampleDFlashDraft(logits, streams, 4);
    EXPECT_TRUE(point_mass.token_ids_are_point_mass);
    EXPECT_FALSE(point_mass.all_probs.defined());
    EXPECT_TRUE(torch::equal(point_mass.token_ids.cpu(), torch::full({2, 7}, 3, torch::kInt32)));
}

TEST_F(MtpExecutorTest, DFlashSeededDraftSamplingIsReproducible) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DFLASH;
    config.gen_num_per_cycle    = 7;
    config.dspark_mask_token_id = 3;
    auto components             = createMtpExecutorComponents(config);
    auto make_seeded_stream     = [&]() {
        auto query                          = std::make_shared<GenerateInput>();
        query->input_ids                    = torch::tensor({0, 1}, torch::kInt32);
        query->generate_config              = std::make_shared<GenerateConfig>();
        query->generate_config->random_seed = 913;
        return std::make_shared<NormalGenerateStream>(
            query, components.model_config, components.runtime_config, components.resource_context, nullptr);
    };
    auto                     first   = make_seeded_stream();
    auto                     second  = make_seeded_stream();
    auto                     options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto                     logits  = torch::tensor({0.0f, 0.3f, 0.6f, 0.9f}, options).expand({7, 4});
    spec::SpeculativeSampler sampler({}, 7);
    auto                     a = sampler.sampleDFlashDraft(logits, {first}, 4);
    auto                     b = sampler.sampleDFlashDraft(logits, {second}, 4);
    EXPECT_TRUE(torch::equal(a.token_ids, b.token_ids));
    EXPECT_TRUE(torch::equal(a.all_probs, b.all_probs));
}

TEST_F(MtpExecutorTest, DFlashPartialRejectionUsesTargetResidualWithPaddedVocabulary) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DFLASH;
    config.gen_num_per_cycle    = 7;
    config.dspark_mask_token_id = 3;
    auto components             = createMtpExecutorComponents(config);
    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    // Stochastic request with a nucleus containing one token. It must retain
    // dense q, then reject against a target assigning that token zero mass.
    stream->generateConfig()->top_p  = 0.001f;
    auto                     options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto                     logits  = torch::tensor({0.0f, 1.0f, 2.0f, 3.0f}, options).expand({7, 4});
    spec::SpeculativeSampler sampler({}, 7);
    auto                     draft = sampler.sampleDFlashDraft(logits, {stream}, 4);
    ASSERT_FALSE(draft.token_ids_are_point_mass);
    for (int64_t first_rejected : {0, 3, 6}) {
        SamplerOutput target;
        target.all_probs = torch::zeros({1, 8, 128}, options);
        target.all_probs.narrow(1, first_rejected, 8 - first_rejected).select(2, 0).fill_(1.0f);
        target.all_probs.narrow(1, 0, first_rejected).select(2, 3).fill_(1.0f);
        target.token_ids = torch::zeros({8, 1}, options.dtype(torch::kInt32));
        target.token_ids.narrow(0, 0, first_rejected).fill_(3);
        auto result = sampler.forward(makeSpecSamplingParams({stream}), draft, target);
        EXPECT_EQ(result.accept_len.cpu()[0].item<int32_t>(), first_rejected + 1);
        auto tokens = result.accept_tokens.cpu()[0];
        EXPECT_EQ(tokens[first_rejected].item<int32_t>(), 0);
        EXPECT_TRUE(torch::equal(tokens.narrow(0, 0, first_rejected), torch::full({first_rejected}, 3, torch::kInt32)));
    }
}

TEST_F(MtpExecutorTest, testGenerationCaptureOptInKeepsLmHeadAndDraftSampling) {
    for (const bool capture_hidden_states : {false, true}) {
        SCOPED_TRACE(capture_hidden_states);
        runSingleBatchPrefillScenario(false, true, nullptr, nullptr, capture_hidden_states);
    }
}

TEST_F(MtpExecutorTest, testSingleBatchPrefill) {
    runSingleBatchPrefillScenario(/*simulate_cp_mutation=*/false);
}

// Phase-1 speculative recording: prefill batches only, request timing via the
// shared FIFO enqueue path (request_id itself is scheduler-side and asserted
// by RecordingEngineTest). Death test for singleton isolation.
TEST_F(MtpExecutorTest, PrefillStepRecordsBatch) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    ASSERT_EXIT(
        {
            char directory[] = "/tmp/rtp-mtp-record-prefill-XXXXXX";
            ASSERT_NE(mkdtemp(directory), nullptr);
            setenv("LOG_PATH", directory, 1);
            const auto batch_config =
                std::string("alog.max_msg_len=0\nalog.logger.batch_schedule=INFO, batchScheduleAppender\n")
                + "inherit.batch_schedule=false\nalog.appender.batchScheduleAppender=FileAppender\n"
                  "alog.appender.batchScheduleAppender.fileName="
                + std::string(directory)
                + "/batch_schedule.log\n"
                  "alog.appender.batchScheduleAppender.layout=PatternLayout\n"
                  "alog.appender.batchScheduleAppender.layout.LogPattern=%%m\n"
                  "alog.appender.batchScheduleAppender.async_flush=true\n";
            alog::Configurator::configureLoggerFromString(batch_config.c_str());
            MtpExecutorTestConfig test_config;
            test_config.enable_batch_record = true;
            MtpExecutorComponents components;
            runSingleBatchPrefillScenario(false, true, &test_config, &components);
            // Empty alignment round must not record anything new.
            ASSERT_TRUE(components.executor->process({}).ok());
            // close() drains the recorder queue before flushing alog; flushing
            // alog alone cannot wait for records still queued in the recorder.
            ExecutionRecorder::instance().close();
            std::ifstream in(std::string(directory) + "/batch_schedule.log");
            ASSERT_TRUE(in.good());
            const std::string  batches((std::istreambuf_iterator<char>(in)), {});
            std::istringstream lines(batches);
            size_t             batch_count = 0;
            for (std::string line; std::getline(lines, line);) {
                if (!line.empty()) {
                    ++batch_count;
                }
            }
            EXPECT_EQ(batch_count, 1u) << "expected only the prefill batch; empty process() must not record: "
                                       << batches;
            EXPECT_NE(batches.find("\"phase\":\"prefill\""), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"input_len\":4"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"q_len\":4"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"kv_len\":0"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"ttft_us\":"), std::string::npos) << batches;
            EXPECT_EQ(batches.find("\"ttft_us\":null"), std::string::npos) << batches;
            {
                const auto key_pos = batches.find("\"step_duration_us\":");
                ASSERT_NE(key_pos, std::string::npos) << batches;
                ASSERT_GT(std::stoull(batches.substr(key_pos + strlen("\"step_duration_us\":"), 12)), 0u) << batches;
            }
            _exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

// Phase-2 speculative recording: a decode step records one sp_verify row per
// request slot with the verify width as q_len, the pre-verify cached length as
// kv_len, and the accepted token count backfilled at dispatch (same timing
// pattern as ttft_us). Draft-forward composition stays invisible to replay.
TEST_F(MtpExecutorTest, DecodeStepRecordsVerifyRows) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    ASSERT_EXIT(
        {
            char directory[] = "/tmp/rtp-mtp-record-decode-XXXXXX";
            ASSERT_NE(mkdtemp(directory), nullptr);
            setenv("LOG_PATH", directory, 1);
            const auto batch_config =
                std::string("alog.max_msg_len=0\nalog.logger.batch_schedule=INFO, batchScheduleAppender\n")
                + "inherit.batch_schedule=false\nalog.appender.batchScheduleAppender=FileAppender\n"
                  "alog.appender.batchScheduleAppender.fileName="
                + std::string(directory)
                + "/batch_schedule.log\n"
                  "alog.appender.batchScheduleAppender.layout=PatternLayout\n"
                  "alog.appender.batchScheduleAppender.layout.LogPattern=%%m\n"
                  "alog.appender.batchScheduleAppender.async_flush=true\n";
            alog::Configurator::configureLoggerFromString(batch_config.c_str());
            MtpExecutorTestConfig test_config;
            test_config.enable_batch_record = true;
            int64_t kv_len_before           = -1;
            runSingleBatchDecodeScenario(false, &test_config, &kv_len_before);
            ASSERT_GE(kv_len_before, 0);
            rtp_llm::Logger::getBatchScheduleLogger()->flush();
            ExecutionRecorder::instance().close();
            std::ifstream     in(std::string(directory) + "/batch_schedule.log");
            const std::string batches((std::istreambuf_iterator<char>(in)), {});
            EXPECT_NE(batches.find("\"phase\":\"sp_verify\""), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"q_len\":5"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"kv_len\":" + std::to_string(kv_len_before)), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"accept_len\":3"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"request_id\":\"r"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"ttft_us\":"), std::string::npos) << batches;
            EXPECT_EQ(batches.find("\"accept_len\":null"), std::string::npos) << batches;
            EXPECT_EQ(batches.find("\"kv_len\":null"), std::string::npos) << batches;
            {
                const auto key_pos = batches.find("\"step_duration_us\":");
                ASSERT_NE(key_pos, std::string::npos) << batches;
                ASSERT_GT(std::stoull(batches.substr(key_pos + strlen("\"step_duration_us\":"), 12)), 0u) << batches;
            }
            _exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

// The Bresenham decode sampling gate applies to speculative verify steps with
// the same semantics as the normal engine: rate < 1 thins steps without
// spending credit on non-recordable (empty/warmup) rounds.
TEST_F(MtpExecutorTest, DecodeSampleRateThinsSpVerifyRecords) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    ASSERT_EXIT(
        {
            char directory[] = "/tmp/rtp-mtp-record-sample-XXXXXX";
            ASSERT_NE(mkdtemp(directory), nullptr);
            setenv("LOG_PATH", directory, 1);
            const auto batch_config =
                std::string("alog.max_msg_len=0\nalog.logger.batch_schedule=INFO, batchScheduleAppender\n")
                + "inherit.batch_schedule=false\nalog.appender.batchScheduleAppender=FileAppender\n"
                  "alog.appender.batchScheduleAppender.fileName="
                + std::string(directory)
                + "/batch_schedule.log\n"
                  "alog.appender.batchScheduleAppender.layout=PatternLayout\n"
                  "alog.appender.batchScheduleAppender.layout.LogPattern=%%m\n"
                  "alog.appender.batchScheduleAppender.async_flush=true\n";
            alog::Configurator::configureLoggerFromString(batch_config.c_str());
            MtpExecutorTestConfig test_config;
            test_config.enable_batch_record       = true;
            test_config.record_decode_sample_rate = 0.5;
            // First decode step: credit 0.5 < 1.0 -> the step is skipped whole.
            runSingleBatchDecodeScenario(false, &test_config, nullptr);
            rtp_llm::Logger::getBatchScheduleLogger()->flush();
            ExecutionRecorder::instance().close();
            std::ifstream     in(std::string(directory) + "/batch_schedule.log");
            const std::string batches((std::istreambuf_iterator<char>(in)), {});
            EXPECT_EQ(batches.find("\"phase\":\"sp_verify\""), std::string::npos) << batches;
            _exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

TEST_F(MtpExecutorTest, testSingleBatchPrefillRestoresCpInputBeforeDraftShift) {
    runSingleBatchPrefillScenario(/*simulate_cp_mutation=*/true);
}

TEST_F(MtpExecutorTest, testCpPrefillDoesNotFallBackWithoutHiddenBuffers) {
    runSingleBatchPrefillScenario(/*simulate_cp_mutation=*/true, /*with_cp_hidden_buffers=*/false);
}

TEST_F(MtpExecutorTest, testTargetOnlyFrontendMetricsReachTerminalBeforeEarlyReturn) {
    ScopedMtpMetricsServing serving;
    enable_frontend_metrics = true;
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, false);
}

TEST_F(MtpExecutorTest, testTargetOnlyFrontendMetricsReachTerminalAfterAlignment) {
    ScopedMtpMetricsServing serving;
    enable_frontend_metrics = true;
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true);
}

TEST_F(MtpExecutorTest, testTargetOnlyFrontendMetricsAreSuppressedDuringWarmup) {
    ScopedMtpMetricsServing      serving;
    ScopedKmonMetricsSuppression warmup;
    enable_frontend_metrics = true;
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, false);
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true);
}

struct MtpCaptureOutcomeCase {
    const char* name;
    const char* error;
    bool        explicit_capture = true;
    bool        existing_error   = false;
};

class MtpCaptureOutcomeTest:
    public MtpExecutorTest,
    public testing::WithParamInterface<std::tuple<SpeculativeType, bool, MtpCaptureOutcomeCase>> {};

TEST_P(MtpCaptureOutcomeTest, ReportsTargetOutcomeAfterRequiredAlignmentBeforeDispatch) {
    const auto sp_type = std::get<0>(GetParam());
    const bool multi_dp = std::get<1>(GetParam());
    const auto& test_case = std::get<2>(GetParam());
    const ErrorInfo error = test_case.error[0] ? ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, test_case.error) : ErrorInfo{};
    runTargetOnlyPrefillScenario(RoleType::PREFILL,
                                 multi_dp,
                                 multi_dp || sp_type == SP_TYPE_DSPARK,
                                 /*simulate_cp_mutation=*/multi_dp,
                                 /*cancel_capture_during_forward=*/false,
                                 sp_type,
                                 test_case.existing_error,
                                 /*reject_capture_admission=*/false,
                                 test_case.explicit_capture,
                                 error);
}

INSTANTIATE_TEST_SUITE_P(
    CaptureSemantics,
    MtpCaptureOutcomeTest,
    testing::Combine(testing::Values(SP_TYPE_MTP, SP_TYPE_DSPARK),
                     testing::Bool(),
                     testing::Values(MtpCaptureOutcomeCase{"HookFailure", "capture hook failed"},
                                     MtpCaptureOutcomeCase{"BareZeroToken", "capture hook failed", false},
                                     MtpCaptureOutcomeCase{"ExistingError", "capture hook failed", true, true},
                                     MtpCaptureOutcomeCase{"CaptureSuccess", ""})),
    [](const testing::TestParamInfo<MtpCaptureOutcomeTest::ParamType>& info) {
        return std::string(std::get<0>(info.param) == SP_TYPE_DSPARK ? "DSpark" : "Mtp")
               + (std::get<1>(info.param) ? "MultiDp" : "SingleDp") + std::get<2>(info.param).name;
    });

TEST_F(MtpExecutorTest, testTargetOnlyRunsTargetPrefillWithoutDraftOrSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, false);
}

TEST_F(MtpExecutorTest, testTargetOnlyRunsDraftPrefillForMultiDpAlignmentWithoutSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true);
}

TEST_F(MtpExecutorTest, testDSparkTargetOnlySingleDpRunsCommitBeforeDispatch) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, true, false, false, SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testDSparkTargetOnlyMultiDpAlignmentRunsCommitDraftAfterTargetWithoutSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true, false, false, SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testCaptureReservationRoutesPresetAdmissionOnlyToTargetModel) {
    for (const auto sp_type : {SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (const bool admitted : {false, true}) {
            SCOPED_TRACE(static_cast<int>(sp_type));
            SCOPED_TRACE(admitted);
            MtpExecutorTestConfig config;
            config.sp_type                     = sp_type;
            config.role_type                   = RoleType::PREFILL;
            config.dspark_mask_token_id        = sp_type == SP_TYPE_DSPARK ? 0 : -1;
            config.enable_hidden_state_capture = true;
            auto components                    = createMtpExecutorComponents(config);
            auto stream                        = createContextStream(
                components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3}, 0);
            auto*                            target             = components.fake_target_model.get();
            auto*                            draft              = components.fake_draft_model.get();
            auto*                            draft_prefill      = components.fake_draft_prefill_model.get();
            auto                             cancellation_count = std::make_shared<std::atomic<int>>(0);
            HiddenStateCaptureReservationPtr preset;
            if (admitted) {
                preset = std::make_shared<HiddenStateCaptureReservation>(
                    [cancellation_count]() noexcept { ++*cancellation_count; });
            }
            target->setCaptureAdmission(preset);
            setupFakeModels(components.executor.get(),
                            std::move(components.fake_target_model),
                            std::move(components.fake_draft_model),
                            std::move(components.fake_fast_topk_sampler),
                            std::move(components.fake_speculative_sampler),
                            std::move(components.fake_sampler),
                            std::move(components.fake_draft_prefill_model));
            const auto request_id  = stream->streamId();
            auto       reservation = components.executor->tryReserveHiddenStateCapture(request_id, 4);
            EXPECT_EQ(reservation.ok(), admitted);
            if (!admitted) {
                EXPECT_EQ(reservation.status().code(), ErrorCode::HIDDEN_STATE_CAPTURE_BACKPRESSURE);
            }
            EXPECT_EQ(reservation.value(), preset);
            stream->setHiddenStateCaptureReservation(std::move(reservation.value()));
            EXPECT_EQ(stream->hasHiddenStateCaptureReservation(), admitted);
            EXPECT_EQ(target->captureReservationAttempts(), (vector<pair<int64_t, int64_t>>{{request_id, 4}}));
            EXPECT_TRUE(draft->captureReservationAttempts().empty());
            EXPECT_TRUE(draft_prefill->captureReservationAttempts().empty());
            EXPECT_TRUE(draft->capturedRequests().empty());
            EXPECT_TRUE(draft_prefill->capturedRequests().empty());

            // This token must not capture a model or Executor just to cancel.
            components.executor->setTargetModel(nullptr);
            EXPECT_EQ(components.executor->tryReserveHiddenStateCapture(request_id, 4).status().code(),
                      ErrorCode::EXECUTION_EXCEPTION);
            components.executor.reset();
            stream->cancelHiddenStateCapture();
            stream->cancelHiddenStateCapture();
            EXPECT_FALSE(stream->hasHiddenStateCaptureReservation());
            EXPECT_EQ(cancellation_count->load(), admitted ? 1 : 0);
        }
    }
}

TEST_F(MtpExecutorTest, testCaptureAdmissionMissPreservesTargetOnlyAndCpAlignmentResponses) {
    for (const auto sp_type : {SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        SCOPED_TRACE(static_cast<int>(sp_type));
        runTargetOnlyPrefillScenario(
            RoleType::PREFILL, false, sp_type == SP_TYPE_DSPARK, false, false, sp_type, false, true);
        runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true, true, false, sp_type, false, true);
    }
}

TEST_F(MtpExecutorTest, testTargetOnlyCaptureCancellationPreservesRequiredForwardPath) {
    struct Scenario {
        const char*     name;
        SpeculativeType type;
        bool            multi_dp;
        bool            draft_forward;
    };
    const Scenario scenarios[] = {
        {"mtp-single-dp", SP_TYPE_MTP, false, false},
        {"mtp-multi-dp", SP_TYPE_MTP, true, true},
        {"dspark-single-dp-commit", SP_TYPE_DSPARK, false, true},
        {"dspark-multi-dp-commit", SP_TYPE_DSPARK, true, true},
    };
    for (const auto& scenario : scenarios) {
        for (const bool cancel_during_forward : {false, true}) {
            SCOPED_TRACE(scenario.name);
            SCOPED_TRACE(cancel_during_forward);
            runTargetOnlyPrefillScenario(RoleType::PREFILL,
                                         scenario.multi_dp,
                                         scenario.draft_forward,
                                         false,
                                         cancel_during_forward,
                                         scenario.type);
        }
    }
}

TEST_F(MtpExecutorTest, testCaptureCancellationDoesNotOverwriteExistingStreamError) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, false, false, true, SP_TYPE_MTP, true);
}

TEST_F(MtpExecutorTest, testTargetOnlyRestoresCpInputBeforeDummyDraftShift) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true, true);
}

TEST_F(MtpExecutorTest, testDSparkTargetOnlyRestoresCpInputBeforeCommitAlignment) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true, true, false, SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testTargetOnlyEarlyReturnRequiresSingleDpReplica) {
    EXPECT_TRUE(MtpExecutor::canEarlyReturnTargetOnlyPrefill(1));
    EXPECT_FALSE(MtpExecutor::canEarlyReturnTargetOnlyPrefill(2));
}

TEST_F(MtpExecutorTest, testEmptyDecodeIsSkipped) {
    EXPECT_TRUE(MtpExecutor::shouldSkipEmptyDecode(true));
    EXPECT_FALSE(MtpExecutor::shouldSkipEmptyDecode(false));
}

TEST_F(MtpExecutorTest, testHiddenStateCapturePolicy) {
    const std::vector<int64_t> configured_layer_ids = {0, 2};

    EXPECT_EQ(selectHiddenStateCaptureLayerIds(
                  HiddenStateCaptureModelRole::TARGET, RoleType::PREFILL, false, configured_layer_ids),
              configured_layer_ids);
    EXPECT_EQ(selectHiddenStateCaptureLayerIds(
                  HiddenStateCaptureModelRole::TARGET, RoleType::PDFUSION, false, configured_layer_ids),
              configured_layer_ids);
    EXPECT_TRUE(selectHiddenStateCaptureLayerIds(
                    HiddenStateCaptureModelRole::TARGET, RoleType::DECODE, false, configured_layer_ids)
                    .empty());
    EXPECT_TRUE(selectHiddenStateCaptureLayerIds(
                    HiddenStateCaptureModelRole::TARGET, RoleType::PREFILL, true, configured_layer_ids)
                    .empty());
    EXPECT_TRUE(selectHiddenStateCaptureLayerIds(
                    HiddenStateCaptureModelRole::DRAFT, RoleType::PREFILL, false, configured_layer_ids)
                    .empty());
}

TEST_F(MtpExecutorTest, testTargetOnlyPrefillCollectsContextTokenAndTpsMetrics) {
    MtpExecutorTestConfig test_config;
    test_config.role_type = RoleType::PREFILL;
    auto components       = createMtpExecutorComponents(test_config);
    auto stream           = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3}, 0);

    StreamGroups        stream_groups({stream});
    MtpMetricsCollector metrics_collector;
    components.executor->collectPrefillMetrics(
        stream_groups, metrics_collector, /*schedule_time_us=*/1, /*model_forward_us=*/123);

    const auto& executor_collector = metrics_collector.executor_collector;
    EXPECT_EQ(executor_collector.context_batch_size, 1);
    EXPECT_EQ(executor_collector.execute_token_size, 4);
    EXPECT_EQ(executor_collector.max_seq_len, 4);
    EXPECT_EQ(executor_collector.context_batch_size_when_has_context, 1);
    EXPECT_EQ(executor_collector.execute_token_size_when_has_context, 4);
    EXPECT_EQ(executor_collector.max_seq_len_when_has_context, 4);
    EXPECT_EQ(executor_collector.model_forward_us, 123);
    EXPECT_TRUE(metrics_collector.tps_collector.hasContextTPS());
    EXPECT_TRUE(metrics_collector.tps_collector.hasContextTPSWithCache());
    EXPECT_DOUBLE_EQ(metrics_collector.tps_collector.totalTPS(), 4.0);
}

TEST_F(MtpExecutorTest, testDpFakeDecodePreservesDecodeWorkContract) {
    constexpr int         propose_step = 4;
    MtpExecutorTestConfig test_config;
    test_config.role_type         = RoleType::DECODE;
    test_config.gen_num_per_cycle = propose_step;
    auto components               = createMtpExecutorComponents(test_config);
    auto fake_decode_stream       = MtpExecutor::createMinFakeDecodeStream(propose_step,
                                                                     components.model_config,
                                                                     components.runtime_config,
                                                                     components.resource_context,
                                                                     components.model_config.vocab_size);

    // NormalEngine uses this stream when a DP decode rank is idle. It must remain decode work so the rank enters
    // the same model collective sequence; skipping it requires a separate cross-rank collective-safety proof.
    ASSERT_NE(fake_decode_stream, nullptr);
    EXPECT_TRUE(fake_decode_stream->isFakeStream());
    EXPECT_FALSE(fake_decode_stream->isContextStream());
    EXPECT_FALSE(fake_decode_stream->generateConfig()->isPrefillOnly());
    ASSERT_NE(fake_decode_stream->getSPOutputBuffer(), nullptr);
    EXPECT_EQ(fake_decode_stream->getSPOutputBuffer()->propose_step, propose_step);
}

TEST_F(MtpExecutorTest, testDecodeRoleRejectsPrefillOnlyWithoutModelWork) {
    MtpExecutorTestConfig test_config;
    test_config.role_type = RoleType::DECODE;
    auto components       = createMtpExecutorComponents(test_config);

    auto stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3}, 0);
    EXPECT_TRUE(stream->generateConfig()->isPrefillOnly());
    EXPECT_TRUE(stream->generateConfig()->reuse_cache);
    EXPECT_FALSE(stream->reuseCache());

    auto* target_model   = components.fake_target_model.get();
    auto* draft_model    = components.fake_draft_model.get();
    auto* target_sampler = components.fake_sampler.get();
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok());
    ASSERT_TRUE(stream->hasError());
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(stream->stopReason(), kDecodeRolePrefillOnlyError);

    auto output = stream->nextOutput();
    ASSERT_FALSE(output.ok());
    EXPECT_EQ(output.status().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(target_model->forwardCount(), 0);
    EXPECT_EQ(draft_model->forwardCount(), 0);
    EXPECT_EQ(target_sampler->forwardCount(), 0);
}

TEST_F(MtpExecutorTest, testPrepareStreamsRejectsMixedPrefillExecutionBatchPerRequest) {
    MtpExecutorTestConfig test_config;
    test_config.role_type = RoleType::PDFUSION;
    auto components       = createMtpExecutorComponents(test_config);

    for (bool generation_first : {false, true}) {
        SCOPED_TRACE(generation_first ? "generation-first" : "prefill-first");
        auto prefill_only = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1}, 0);
        auto generation = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {2, 3}, 1);
        auto streams = generation_first ? std::list<GenerateStreamPtr>{generation, prefill_only} :
                                          std::list<GenerateStreamPtr>{prefill_only, generation};

        std::list<GenerateStreamPtr> prefill_streams;
        std::list<GenerateStreamPtr> decode_streams;
        components.executor->prepareStreams(streams, prefill_streams, decode_streams);

        EXPECT_TRUE(prefill_streams.empty());
        EXPECT_TRUE(decode_streams.empty());
        for (const auto& stream : {prefill_only, generation}) {
            EXPECT_TRUE(stream->hasError());
            EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(stream->stopReason(), kMixedExecutionModeBatchError);
        }
    }
}

TEST_F(MtpExecutorTest, testCPChunkedPrefillRestoresGlobalPositionIds) {
    // Use the real CP splitter with fake model forwards and TP collectives.
    for (const bool explicit_position_ids : {false, true}) {
        for (const bool middle_chunk : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << "explicit_position_ids=" << explicit_position_ids << ", middle_chunk=" << middle_chunk);
            MtpExecutorTestConfig test_config;
            test_config.gen_num_per_cycle                         = 2;
            test_config.mm_position_ids_style                     = explicit_position_ids ? MROPE : DEFAULT;
            test_config.position_id_len_factor                    = explicit_position_ids ? 3 : 1;
            auto  components                                      = createMtpExecutorComponents(test_config);
            auto& executor                                        = *components.executor;
            executor.parallelism_config_.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
            executor.warm_up_ = true;  // Stop after draft forward, before draft sampling.

            constexpr int prefix_len = 4;
            constexpr int chunk_len  = 8;
            const int     prompt_len = prefix_len + chunk_len + (middle_chunk ? 2 : 0);
            vector<int>   prompt{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1};
            prompt.resize(prompt_len);
            auto stream = createContextStream(
                components.model_config, components.runtime_config, components.resource_context, prompt);
            stream->setReuseLength(prefix_len);
            stream->setChunkSize(chunk_len);
            stream->enableWarmupChunkWindow();
            ASSERT_EQ(stream->isMiddleChunk(), middle_chunk);

            torch::Tensor prompt_positions;
            if (explicit_position_ids) {
                prompt_positions =
                    (torch::arange(prompt_len, torch::kInt32).unsqueeze(1) * 10 + torch::arange(3, torch::kInt32))
                        .flatten();
                stream->setContextPositionIds(prompt_positions);
            }

            GptModelInputs target_input;
            target_input.combo_tokens      = torch::tensor({0, 1, 2, 3, 0, 1, 2, 3}, torch::kInt32);
            target_input.input_lengths     = torch::tensor({chunk_len}, torch::kInt32);
            target_input.prefix_lengths    = torch::tensor({prefix_len}, torch::kInt32);
            target_input.lm_output_indexes = torch::tensor({chunk_len - 1}, torch::kInt32);
            if (explicit_position_ids) {
                target_input.combo_position_ids = prompt_positions.narrow(0, prefix_len * 3, chunk_len * 3);
            }
            GptModelOutputs target_output;
            target_output.logits            = torch::zeros({1, 4});
            target_output.all_hidden_states = torch::zeros({chunk_len / 2, 2});
            components.fake_target_model->setInputs({target_input});
            components.fake_target_model->setOutputs({target_output});
            components.fake_target_model->forward_hook = [explicit_position_ids](GptModelInputs& input) {
                ParallelismConfig cp_config;
                cp_config.tp_size = 2;
                cp_config.tp_rank = 0;
                torch_ext::PyContextParallelParams cp_params;
                ZigZagProcessor(cp_config).handleInputs(input, cp_params);
                const int factor = explicit_position_ids ? 3 : 1;
                EXPECT_EQ(input.combo_tokens.numel(), chunk_len / 2);
                EXPECT_EQ(input.combo_position_ids.numel(), chunk_len / 2 * factor);
                // Preserve the real rank-local shape, but give the old buggy
                // memmove enough backing storage to fail assertions safely.
                auto storage         = torch::full({chunk_len * factor}, -999, input.combo_position_ids.options());
                auto local_positions = storage.narrow(0, 0, input.combo_position_ids.numel());
                local_positions.copy_(input.combo_position_ids);
                input.combo_position_ids = local_positions;
            };

            GptModelInputs draft_input     = target_input;
            draft_input.combo_tokens       = torch::tensor({1, 2, 3, 0, 1, 2, 3, middle_chunk ? 0 : 2}, torch::kInt32);
            draft_input.last_hidden_states = target_output.all_hidden_states;
            if (explicit_position_ids) {
                auto tail = middle_chunk ? torch::tensor({120, 121, 122}, torch::kInt32) :
                                           torch::tensor({112, 112, 112}, torch::kInt32);
                draft_input.combo_position_ids =
                    torch::cat({prompt_positions.narrow(0, (prefix_len + 1) * 3, (chunk_len - 1) * 3), tail});
            }
            components.fake_draft_model->setInputs({draft_input});
            components.fake_draft_model->setOutputs({GptModelOutputs{}});
            components.fake_sampler->setInputs({SamplerInputs{target_output.logits}});
            components.fake_sampler->setOutputs({SamplerOutput{torch::tensor({{2}}, torch::kInt32)}});
            executor.setTargetModel(std::move(components.fake_target_model));
            executor.setDraftModel(std::move(components.fake_draft_model));
            executor.setSampler(std::move(components.fake_sampler));
            MtpMetricsCollector metrics;
            EXPECT_TRUE(executor.prefillStep({stream}, metrics, 0).ok());
        }
    }
}

TEST_F(MtpExecutorTest, testDSparkPrefillCommitDoesNotUseTargetVerifyContract) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle    = 3;
    test_config.vocab_size_override  = test_config.vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    test_config.role_type            = RoleType::PREFILL;
    auto components                  = createMtpExecutorComponents(test_config);

    GenerateStreamPtr stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});

    GptModelInputs target_input;
    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3}, torch::kInt32);

    GptModelOutputs target_output;
    target_output.logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f}).reshape({1, 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f}).reshape({4, 2});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    GptModelInputs commit_input     = target_input;
    commit_input.last_hidden_states = target_output.all_hidden_states;
    components.fake_draft_prefill_model->setInputs({commit_input});
    components.fake_draft_prefill_model->setOutputs({GptModelOutputs{}});
    components.fake_draft_prefill_model->expectTargetVerify(false);

    auto publication_events = std::make_shared<std::vector<std::string>>();
    components.fake_target_model->setEventLog(publication_events, "target");
    components.fake_draft_prefill_model->setEventLog(publication_events, "draft");
    auto assert_not_dispatched = [stream]() {
        EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    };
    components.fake_target_model->setPublicationObserver(assert_not_dispatched);
    components.fake_draft_prefill_model->setPublicationObserver(assert_not_dispatched);

    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1}, torch::kInt32).reshape({1, 1})};
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ((std::vector<std::string>{
                  "target.forward", "draft.forward", "target.wait_publication", "draft.wait_publication"}),
              *publication_events);
    EXPECT_EQ((std::vector<int>{0, 1, 2, 3, 1}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    EXPECT_TRUE(stream->getProposeToken().empty());
}

namespace {

enum class PublicationOutcome {
    Success,
    Error,
    Exception
};

struct PublicationCase {
    const char*        name;
    int                tp_size;
    PublicationOutcome target;
    PublicationOutcome draft;
    bool               peer_ok;
};

/** Exercise the real TP publication reduction while scripting the collective's peer result. */
class PublicationCollectives {
public:
    explicit PublicationCollectives(std::function<bool(bool)> reduce) {
        ops_ = py::module_::import("types").attr("ModuleType")("mtp_publication_test").cast<py::module_>();
        registerExecCtxOps(ops_);
        ops_.attr("register_comm_ops")(
            py::cpp_function([](const std::vector<torch::Tensor>&, int64_t root, int mode) {
                EXPECT_EQ(root, 0);
                EXPECT_EQ(mode, static_cast<int>(ParallelMode::TP));
            }),
            py::cpp_function([reduce](torch::Tensor status, int op, int mode, py::object dest) {
                EXPECT_EQ(op, static_cast<int>(ReduceOp::Min));
                EXPECT_EQ(mode, static_cast<int>(ParallelMode::TP));
                EXPECT_TRUE(dest.is_none());
                return torch::full_like(status, reduce(status.item<int32_t>() != 0));
            }),
            py::cpp_function([](py::args) { ADD_FAILURE() << "unexpected allgather"; }),
            py::cpp_function([](py::args) { ADD_FAILURE() << "unexpected isend"; }),
            py::cpp_function([](py::args) { ADD_FAILURE() << "unexpected irecv"; }));
    }

    ~PublicationCollectives() {
        ops_.attr("clear_comm_ops")();
    }

private:
    py::module_ ops_;
};

}  // namespace

class MtpExecutorPublicationTest: public MtpExecutorTest, public ::testing::WithParamInterface<PublicationCase> {
public:
    static void SetUpTestSuite() {
        interpreter_ = std::make_unique<py::scoped_interpreter>();
        /** Resolve Python OpenSSL modules before the executable's linked BoringSSL symbols. */
        py::exec(R"(
import os
import sys
flags = sys.getdlopenflags()
try:
    sys.setdlopenflags(flags | os.RTLD_DEEPBIND)
    import hashlib
    import ssl
finally:
    sys.setdlopenflags(flags)
)");
        py::module_::import("torch");
    }

    static void TearDownTestSuite() {
        interpreter_.reset();
    }

private:
    inline static std::unique_ptr<py::scoped_interpreter> interpreter_;
};

TEST_P(MtpExecutorPublicationTest, DispatchesOnlyAfterAllRanksPublishBothModels) {
    const auto& publication = GetParam();
    const bool  local_ok =
        publication.target == PublicationOutcome::Success && publication.draft == PublicationOutcome::Success;
    const bool            success = local_ok && publication.peer_ok;
    MtpExecutorTestConfig test_config;
    test_config.tp_size              = publication.tp_size;
    test_config.gen_num_per_cycle    = 3;
    test_config.vocab_size_override  = test_config.vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    test_config.role_type            = RoleType::PREFILL;
    auto components                  = createMtpExecutorComponents(test_config);

    GenerateStreamPtr stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});

    GptModelInputs target_input;
    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3}, torch::kInt32);

    GptModelOutputs target_output;
    target_output.logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f}).reshape({1, 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f}).reshape({4, 2});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    int  target_waits          = 0;
    int  draft_waits           = 0;
    int  reductions            = 0;
    auto assert_not_dispatched = [&] {
        EXPECT_FALSE(stream->hasError());
        EXPECT_TRUE(stream->isContextStream());
        EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    };
    auto configure_publication = [&](FakeModel& model, PublicationOutcome outcome, int& waits) {
        model.setPublicationObserver([&, counter = &waits] {
            ++*counter;
            assert_not_dispatched();
        });
        if (outcome == PublicationOutcome::Error) {
            model.setPublicationResult("store publication failed");
        } else if (outcome == PublicationOutcome::Exception) {
            model.setPublicationException(std::make_exception_ptr(std::runtime_error("store wait threw")));
        }
    };
    configure_publication(*components.fake_target_model, publication.target, target_waits);
    configure_publication(*components.fake_draft_prefill_model, publication.draft, draft_waits);
    PublicationCollectives collectives([&](bool reported_local_ok) {
        ++reductions;
        EXPECT_EQ(target_waits, 1);
        EXPECT_EQ(draft_waits, 1);
        EXPECT_EQ(reported_local_ok, local_ok);
        assert_not_dispatched();
        return reported_local_ok && publication.peer_ok;
    });

    GptModelInputs commit_input     = target_input;
    commit_input.last_hidden_states = target_output.all_hidden_states;
    components.fake_draft_prefill_model->setInputs({commit_input});
    components.fake_draft_prefill_model->setOutputs({GptModelOutputs{}});
    components.fake_draft_prefill_model->expectTargetVerify(false);

    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1}, torch::kInt32).reshape({1, 1})};
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    auto* target_model  = components.fake_target_model.get();
    auto* draft_prefill = components.fake_draft_prefill_model.get();
    auto* draft_model   = components.fake_draft_model.get();
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ(target_model->forwardCount(), 1u);
    EXPECT_EQ(draft_prefill->forwardCount(), 1u);
    EXPECT_EQ(draft_model->forwardCount(), 0u);
    EXPECT_EQ(target_waits, 1);
    EXPECT_EQ(draft_waits, 1);
    EXPECT_EQ(reductions, publication.tp_size > 1 ? 1 : 0);
    EXPECT_EQ(stream->hasError(), !success);
    /** specUpdate clears context before checking errors, so unchanged tokens alone cannot exclude dispatch. */
    EXPECT_EQ(stream->isContextStream(), !success);
    if (success) {
        EXPECT_EQ((std::vector<int>{0, 1, 2, 3, 1}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    } else {
        EXPECT_EQ(stream->statusInfo().code(), ErrorCode::CACHE_STORE_STORE_FAILED);
        EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    }
    EXPECT_TRUE(stream->getProposeToken().empty());
}

INSTANTIATE_TEST_SUITE_P(
    DSpark,
    MtpExecutorPublicationTest,
    ::testing::Values(
        PublicationCase{"SingleRankSuccess", 1, PublicationOutcome::Success, PublicationOutcome::Success, true},
        PublicationCase{"SingleRankBothFail", 1, PublicationOutcome::Exception, PublicationOutcome::Error, true},
        PublicationCase{"AllRanksSuccess", 2, PublicationOutcome::Success, PublicationOutcome::Success, true},
        PublicationCase{"PeerOnlyFailure", 2, PublicationOutcome::Success, PublicationOutcome::Success, false},
        PublicationCase{"TargetError", 2, PublicationOutcome::Error, PublicationOutcome::Success, true},
        PublicationCase{"DraftError", 2, PublicationOutcome::Success, PublicationOutcome::Error, true},
        PublicationCase{"TargetException", 2, PublicationOutcome::Exception, PublicationOutcome::Success, true},
        PublicationCase{"DraftException", 2, PublicationOutcome::Success, PublicationOutcome::Exception, true},
        PublicationCase{"BothFail", 2, PublicationOutcome::Exception, PublicationOutcome::Error, true}),
    [](const ::testing::TestParamInfo<PublicationCase>& info) { return info.param.name; });

TEST_F(MtpExecutorTest, testMultiBatchPrefill) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 4;
    auto components               = createMtpExecutorComponents(test_config);

    size_t batch_size = 2;

    // Create context stream
    GenerateStreamPtr stream1 = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});
    GenerateStreamPtr stream2 =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {2, 3});

    // set fake model outputs
    auto target_input  = GptModelInputs{};
    auto target_output = GptModelOutputs{};

    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4, 2}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0, 0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3, 5}, torch::kInt32);
    target_output.logits =
        torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 1.1f, 1.2f, 1.3f, 1.4f}).reshape({(int64_t)batch_size, 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f, 1.01f, 1.02f, 1.03f, 1.04f})
            .reshape({6, 2});

    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    // set fake draft model inputs
    auto draft_input  = GptModelInputs{};
    auto draft_output = GptModelOutputs{};

    draft_input.combo_tokens       = torch::tensor({1, 2, 3, 1, 3, 0}, torch::kInt32);
    draft_input.input_lengths      = torch::tensor({4, 2}, torch::kInt32);
    draft_input.prefix_lengths     = torch::tensor({0, 0}, torch::kInt32);
    draft_input.lm_output_indexes  = torch::tensor({3, 5}, torch::kInt32);
    draft_input.last_hidden_states = target_output.all_hidden_states;
    draft_output.logits =
        torch::tensor({0.5f, 0.6f, 0.7f, 0.8f, 1.5f, 1.6f, 1.7f, 1.8f}).reshape({(int64_t)batch_size, 4});
    draft_output.all_hidden_states =
        torch::tensor({0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f, 0.17f, 0.18f, 1.11f, 1.12f, 1.13f, 1.14f})
            .reshape({6, 2});

    components.fake_draft_model->setInputs({draft_input});
    components.fake_draft_model->setOutputs({draft_output});

    // set fake sampler outputs
    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1, 0}, torch::kInt32).reshape({(int64_t)batch_size, 1})};

    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    // set fake fast topk sampler inputs
    auto fast_topk_sampler_output = spec::FastTopKSamplerOutput{
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}).reshape({(int64_t)batch_size, 4}),
        torch::tensor({2, 1}, torch::kInt32).reshape({(int64_t)batch_size, 1})};

    components.fake_fast_topk_sampler->setInputs({draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({fast_topk_sampler_output});

    // Replace models with fake models
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    // Verify executor was created successfully
    auto status = components.executor->process(ScheduleOutput{{stream1, stream2}});
    ASSERT_TRUE(status.ok());

    // check stream result
    checkOutput(stream1, {0, 1, 2, 3, 1}, {1, 2}, {0.0, 0.0, 1.0, 0.0}, {0.17, 0.18});
    checkOutput(stream2, {2, 3, 0}, {0, 1}, {0.0, 0.0, 1.0, 0.0}, {1.13, 1.14});
}

void MtpExecutorTest::runSingleBatchDecodeScenario(bool                         with_prefill_only,
                                                   const MtpExecutorTestConfig* config_override,
                                                   int64_t*                     out_kv_len_before) {
    // test single batch decode accept partial
    // input [0, 1, 2] + [3]
    // darft [3] + [2, 1, 3]
    // verify [3, 2, 0, 0, 0]
    // accept [3, 2, 0]
    // next draft [1]
    size_t propose_step = 4;
    size_t vocab_size   = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = 4;
    if (config_override) {
        test_config.enable_batch_record       = config_override->enable_batch_record;
        test_config.record_decode_sample_rate = config_override->record_decode_sample_rate;
    }
    test_config.enable_hidden_state_capture = with_prefill_only;
    auto components = createMtpExecutorComponents(test_config);

    size_t batch_size = 1;

    auto stream1_new_tokens        = torch::tensor({{2}}, torch::kInt32);
    auto stream1_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto stream1_draft_token_probs = torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}});

    StreamSpecUpdateInfo spec_update_info1{
        stream1_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream1_hidden_states, stream1_draft_token_probs};

    GenerateStreamPtr stream1 = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info1);
    GenerateStreamPtr prefill_only_stream;
    if (with_prefill_only) {
        prefill_only_stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3}, 0);
        EXPECT_TRUE(prefill_only_stream->generateConfig()->isPrefillOnly());
        EXPECT_TRUE(prefill_only_stream->generateConfig()->reuse_cache);
        EXPECT_FALSE(prefill_only_stream->reuseCache());
    }

    // set fake prefill-only model inputs
    auto prefill_only_input = GptModelInputs{};
    if (with_prefill_only) {
        prefill_only_input.combo_tokens          = torch::tensor({0, 1, 2, 3}, torch::kInt32);
        prefill_only_input.input_lengths         = torch::tensor({4}, torch::kInt32);
        prefill_only_input.prefix_lengths        = torch::tensor({0}, torch::kInt32);
        prefill_only_input.lm_output_indexes     = torch::tensor({3}, torch::kInt32);
        prefill_only_input.skip_lm_head          = true;
        prefill_only_input.capture_hidden_states = true;
    }

    /** A disabled sampling request stays greedy even when its configured top_k is not one. */
    stream1->generateConfig()->do_sample = false;
    stream1->generateConfig()->top_k     = 4;

    // set 3 step draft model outputs
    auto draft_input_1  = GptModelInputs{};
    auto draft_input_2  = GptModelInputs{};
    auto draft_input_3  = GptModelInputs{};
    auto draft_output_1 = createRandomGptModelOutputs(1, 4, 2);
    auto draft_output_2 = createRandomGptModelOutputs(1, 4, 2);
    auto draft_output_3 = createRandomGptModelOutputs(1, 4, 2);

    draft_input_1.combo_tokens       = torch::tensor({3}, torch::kInt32);
    draft_input_1.input_lengths      = torch::tensor({2}, torch::kInt32);
    draft_input_1.sequence_lengths   = torch::tensor({2}, torch::kInt32);
    draft_input_1.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    draft_input_1.last_hidden_states = stream1_hidden_states;

    draft_input_2.combo_tokens       = torch::tensor({2}, torch::kInt32);
    draft_input_2.input_lengths      = torch::tensor({2}, torch::kInt32);
    draft_input_2.sequence_lengths   = torch::tensor({3}, torch::kInt32);
    draft_input_2.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    draft_input_2.last_hidden_states = draft_output_1.all_hidden_states;

    draft_input_3.combo_tokens       = torch::tensor({1}, torch::kInt32);
    draft_input_3.input_lengths      = torch::tensor({2}, torch::kInt32);
    draft_input_3.sequence_lengths   = torch::tensor({4}, torch::kInt32);
    draft_input_3.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    draft_input_3.last_hidden_states = draft_output_2.all_hidden_states;

    auto next_draft_input    = GptModelInputs{};
    auto next_draft_output   = GptModelOutputs{};
    next_draft_output.logits = torch::tensor({1.9f, 1.10f, 1.11f, 1.12f}).reshape({(int64_t)batch_size, 4});
    next_draft_output.all_hidden_states =
        torch::tensor({0.1f, 0.1f, 0.2f, 0.22f, 0.3f, 0.33f, 0.0f, 0.0f, 0.0f, 0.0f}).reshape({5, 2});

    next_draft_input.combo_tokens      = torch::tensor({3, 2, 0}, torch::kInt32);
    next_draft_input.input_lengths     = torch::tensor({3}, torch::kInt32);
    next_draft_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    next_draft_input.lm_output_indexes = torch::tensor({2}, torch::kInt32);

    // set fake model outputs
    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({2, 3, 2, 1, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({5}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({0, 1, 2, 3, 4}, torch::kInt32);

    auto target_prepare_input                    = GptModelInputs{};
    target_prepare_input.input_lengths           = torch::tensor({5}, torch::kInt32);
    target_prepare_input.prefix_lengths          = torch::tensor({2}, torch::kInt32);
    target_prepare_input.sequence_lengths_plus_1 = torch::tensor({3}, torch::kInt32);
    target_prepare_input.lm_output_indexes       = torch::tensor({0}, torch::kInt32);
    components.fake_target_model->setPrepareInputs({target_prepare_input});

    target_output.logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 1.1f, 1.2f, 1.3f, 1.4f, 2.1f, 2.2f,
                                          2.3f, 2.4f, 3.1f, 3.2f, 3.3f, 3.4f, 4.1f, 4.2f, 4.3f, 4.4f})
                               .reshape({(int64_t)(batch_size * (propose_step + 1)), 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f, 0.09f, 0.10f})
            .reshape({(int64_t)(propose_step + 1), 2});
    target_output.mtp_target_hidden_states = target_output.all_hidden_states;
    // Replay returns the current features above even if the model's Python
    // attribute still refers to rows from graph capture.
    components.fake_target_model->setMtpTargetHiddenStates(torch::full_like(target_output.all_hidden_states, -1));

    next_draft_input.last_hidden_states = target_output.all_hidden_states.narrow(0, 0, 3);

    if (components.executor->useStreamAsync()) {
        // Async MTP device state keeps the full verify width; only the
        // accepted prefix is committed to the stream after the worker joins.
        next_draft_input.combo_tokens       = torch::tensor({3, 2, 0, 0, 0}, torch::kInt32);
        next_draft_input.input_lengths      = torch::tensor({5}, torch::kInt32);
        next_draft_input.last_hidden_states = target_output.all_hidden_states;
        next_draft_output.all_hidden_states = next_draft_output.all_hidden_states.to(torch::kCUDA);
    }

    components.fake_draft_model->setInputs({draft_input_1, draft_input_2, draft_input_3});
    components.fake_draft_model->setOutputs({draft_output_1, draft_output_2, draft_output_3});
    components.fake_draft_model->expectTargetVerify(false);
    components.fake_draft_prefill_model->setInputs({next_draft_input});
    components.fake_draft_prefill_model->setOutputs({next_draft_output});
    components.fake_draft_prefill_model->expectTargetVerify(false);

    if (with_prefill_only) {
        components.fake_target_model->setInputs({prefill_only_input, target_input});
        components.fake_target_model->setOutputs({GptModelOutputs{}, target_output});
    } else {
        components.fake_target_model->setInputs({target_input});
        components.fake_target_model->setOutputs({target_output});
    }

    // set fake sampler outputs
    auto target_sample_all_probs_data = createRandomVector<float>(batch_size * (propose_step + 1) * vocab_size, 1);
    auto sampler_input                = SamplerInputs{target_output.logits};
    auto sampler_output =
        SamplerOutput{torch::tensor({3, 2, 0, 0, 0}, torch::kInt32).reshape({(int64_t)batch_size, 5})};
    sampler_output.all_probs = torch::tensor(target_sample_all_probs_data)
                                   .reshape({(int64_t)(batch_size * (propose_step + 1)), (int64_t)vocab_size});
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    // draft sampler output [2, 1, 3, 0]
    auto draft_sampler_output_1    = spec::FastTopKSamplerOutput{};
    auto draft_sampler_output_2    = spec::FastTopKSamplerOutput{};
    auto draft_sampler_output_3    = spec::FastTopKSamplerOutput{};
    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{};

    draft_sampler_output_1.token_ids    = torch::tensor({2}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_1.all_probs    = torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({(int64_t)batch_size, 4});
    draft_sampler_output_2.token_ids    = torch::tensor({1}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_2.all_probs    = torch::tensor({0.0f, 0.0f, 0.0f, 1.0f}).reshape({(int64_t)batch_size, 4});
    draft_sampler_output_3.token_ids    = torch::tensor({3}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_3.all_probs    = torch::tensor({1.0f, 0.0f, 0.0f, 0.0f}).reshape({(int64_t)batch_size, 4});
    next_draft_sampler_output.token_ids = torch::tensor({1}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    next_draft_sampler_output.all_probs = torch::tensor({0.0f, 1.0f, 0.0f, 0.0f}).reshape({(int64_t)batch_size, 4});

    if (components.executor->useStreamAsync()) {
        next_draft_sampler_output.token_ids = next_draft_sampler_output.token_ids.to(torch::kCUDA);
        next_draft_sampler_output.all_probs = next_draft_sampler_output.all_probs.to(torch::kCUDA);
    }

    components.fake_fast_topk_sampler->setInputs(
        {draft_output_1.logits, draft_output_2.logits, draft_output_3.logits, next_draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs(
        {draft_sampler_output_1, draft_sampler_output_2, draft_sampler_output_3, next_draft_sampler_output});

    // set fake speculative sampler outputs
    auto accept_tokens                           = torch::tensor({{3, 2, 0, 0, 0}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = accept_tokens;
    speculative_sampler_output.accept_tokens     = accept_tokens.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({3}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    auto draft_spec_sample_input                 = SamplerOutput{};
    auto target_spec_sample_input                = SamplerOutput{};

    vector<vector<float>> draft_all_probs_list;
    draft_all_probs_list.push_back(toVec<float>(stream1_draft_token_probs));
    draft_all_probs_list.push_back(toVec<float>(draft_output_1.logits));
    draft_all_probs_list.push_back(toVec<float>(draft_output_2.logits));
    draft_all_probs_list.push_back(toVec<float>(draft_output_3.logits));
    draft_spec_sample_input.token_ids  = torch::tensor({3, 2, 1, 3}, torch::kInt32).reshape({1, 4});
    draft_spec_sample_input.all_probs  = torch::tensor(catVectors(draft_all_probs_list)).reshape({4, 4});
    target_spec_sample_input.all_probs = draft_spec_sample_input.all_probs;

    components.fake_speculative_sampler->setInputs({draft_spec_sample_input, target_spec_sample_input});
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    // The active draft model runs the decode proposal steps (the first draft
    // token is carried over from the previous cycle); the next-round draft
    // prefill executes on the dedicated prefill slot.
    auto* active_draft_model       = components.fake_draft_model.get();
    auto* draft_prefill_fake_model = components.fake_draft_prefill_model.get();
    auto* fake_target_model        = components.fake_target_model.get();
    auto* fake_speculative_sampler = components.fake_speculative_sampler.get();

    // Replace models with fake models
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    if (with_prefill_only) {
        fake_target_model->setCaptureAdmission(std::make_shared<HiddenStateCaptureReservation>([]() noexcept {}));
        auto reservation = components.executor->tryReserveHiddenStateCapture(prefill_only_stream->streamId(),
                                                                             prefill_only_stream->inputLength());
        ASSERT_TRUE(reservation.ok());
        ASSERT_NE(reservation.value(), nullptr);
        prefill_only_stream->setHiddenStateCaptureReservation(std::move(reservation.value()));
        EXPECT_TRUE(prefill_only_stream->hasHiddenStateCaptureReservation());
    }
    // Verify executor was created successfully
    // Mirror the production enqueue path so recorded rows carry request
    // identity, then capture the pre-step cached length (kv before verify) on
    // the same thread that builds the record rows: the decode step reads the
    // same value after waitPreviousBookkeeping, before any update commits new
    // tokens.
    if (config_override && config_override->enable_batch_record) {
        stream1->recordSchedulerEnqueueTime(autil::TimeUtility::currentTimeInMicroSeconds());
    }
    if (out_kv_len_before && !with_prefill_only) {
        *out_kv_len_before = stream1->seqLength() - 1;
    }
    int profile_starts                    = 0;
    int profile_finishes                  = 0;
    int profile_starts_at_draft_forward   = -1;
    int profile_finishes_at_draft_forward = -1;
    components.executor->setModelForwardCallbacks([&]() { ++profile_starts; }, [&]() { ++profile_finishes; });
    active_draft_model->setForwardObserver([&]() {
        if (profile_starts_at_draft_forward < 0) {
            profile_starts_at_draft_forward   = profile_starts;
            profile_finishes_at_draft_forward = profile_finishes;
        }
    });
    auto status = with_prefill_only ? components.executor->process(ScheduleOutput{{prefill_only_stream, stream1}}) :
                                      components.executor->process(ScheduleOutput{{stream1}});
    ASSERT_TRUE(status.ok());
    EXPECT_EQ(profile_starts_at_draft_forward, 1);
    EXPECT_EQ(profile_finishes_at_draft_forward, 0);
    EXPECT_EQ(profile_starts, 1);
    EXPECT_EQ(profile_finishes, 1);
    stream1->waitPendingAsyncBookkeeping();
    if (components.executor->useStreamAsync()) {
        const auto state = stream1->getMtpAsyncDeviceState();
        EXPECT_GT(state.epoch, 0u);
        EXPECT_EQ(state.next_seq_len_upper_bound, 8);
        ASSERT_TRUE(state.next_seq_len_gpu.defined() && state.next_seq_len_gpu.is_cuda());
        EXPECT_EQ(state.next_seq_len_gpu.cpu().item<int32_t>(), 6);
        EXPECT_EQ(stream1->seqLength(), 6);
    }
    if (with_prefill_only) {
        EXPECT_TRUE(prefill_only_stream->hasEvent(StreamEvents::GenerateDone));
        auto prefill_output = prefill_only_stream->nextOutput();
        ASSERT_TRUE(prefill_output.ok());
        ASSERT_EQ(prefill_output.value().generate_outputs.size(), 1);
        EXPECT_TRUE(prefill_output.value().generate_outputs[0].finished);
        EXPECT_EQ(prefill_output.value().generate_outputs[0].output_ids.sizes(), (torch::IntArrayRef{1, 0}));
    }
    const auto& do_sample = fake_speculative_sampler->last_params.do_sample;
    ASSERT_TRUE(do_sample.defined());
    EXPECT_TRUE(do_sample.device().is_cpu());
    ASSERT_EQ(do_sample.scalar_type(), torch::kBool);
    ASSERT_EQ(do_sample.sizes().vec(), (std::vector<int64_t>{1}));
    EXPECT_FALSE(do_sample[0].item<bool>());
    EXPECT_EQ(active_draft_model->forwardCount(), propose_step - 1);
    EXPECT_EQ(draft_prefill_fake_model->forwardCount(), 1u);
    if (with_prefill_only) {
        EXPECT_EQ(fake_target_model->forwardCount(), 2u);
        EXPECT_EQ(fake_target_model->capturedRequests(),
                  (vector<pair<int64_t, int64_t>>{{prefill_only_stream->streamId(), 4}}));
        EXPECT_TRUE(active_draft_model->captureReservationAttempts().empty());
        EXPECT_TRUE(draft_prefill_fake_model->captureReservationAttempts().empty());
    }
    if (components.executor->useAsyncPrepare()) {
        EXPECT_FALSE(fake_target_model->hasPendingPrepareInputs());
    }

    // check stream result
    checkOutput(stream1, {0, 1, 2, 3, 2, 0}, {0, 1}, {0.0, 1.0, 0.0, 0.0}, {0.3, 0.33});
}

TEST_F(MtpExecutorTest, testSingleBatchDecode) {
    runSingleBatchDecodeScenario(/*with_prefill_only=*/false);
}

TEST_F(MtpExecutorTest, testPdfusionPrefillOnlyDoesNotSkipSingleBatchDecode) {
    runSingleBatchDecodeScenario(/*with_prefill_only=*/true);
}

TEST_F(MtpExecutorTest, testDecodeSpecLogitsCapReplacesInvalidDraftWithTargetToken) {
    size_t propose_step = 2;
    size_t vocab_size   = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = vocab_size;
    auto components                 = createMtpExecutorComponents(test_config);

    auto                 stream_new_tokens        = torch::tensor({{2}}, torch::kInt32);
    auto                 stream_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto                 stream_draft_token_probs = torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}});
    StreamSpecUpdateInfo spec_update_info{
        stream_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream_hidden_states, stream_draft_token_probs};

    GenerateStreamPtr stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
    stream->sampling_state_.logits_processors.push_back(
        std::make_shared<RejectDraftTokenSpecProcessor>(3, stream->outputTokenLen()));

    auto draft_input_1               = GptModelInputs{};
    auto draft_output_1              = GptModelOutputs{};
    draft_input_1.combo_tokens       = torch::tensor({3}, torch::kInt32);
    draft_input_1.input_lengths      = torch::tensor({2}, torch::kInt32);
    draft_input_1.sequence_lengths   = torch::tensor({2}, torch::kInt32);
    draft_input_1.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    draft_input_1.last_hidden_states = stream_hidden_states;
    draft_output_1.logits            = torch::tensor({0.4f, 0.3f, 0.2f, 0.1f}).reshape({1, 4});
    draft_output_1.all_hidden_states = torch::tensor({0.11f, 0.12f}).reshape({1, 2});

    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({2, 3, 0}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({3}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({0, 1, 2}, torch::kInt32);
    target_output.logits = torch::tensor({0.1f, 0.9f, 0.2f, 0.3f, 0.2f, 0.1f, 0.8f, 0.4f, 0.7f, 0.2f, 0.1f, 0.0f})
                               .reshape({3, 4})
                               .to(torch::kCUDA);
    target_output.all_hidden_states = torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f}).reshape({3, 2});

    auto next_draft_input               = GptModelInputs{};
    auto next_draft_output              = GptModelOutputs{};
    next_draft_input.combo_tokens       = torch::tensor({1}, torch::kInt32);
    next_draft_input.input_lengths      = torch::tensor({1}, torch::kInt32);
    next_draft_input.prefix_lengths     = torch::tensor({2}, torch::kInt32);
    next_draft_input.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    next_draft_input.last_hidden_states = target_output.all_hidden_states.narrow(0, 0, 1);
    next_draft_output.logits            = torch::tensor({0.2f, 0.1f, 0.8f, 0.0f}).reshape({1, 4});
    next_draft_output.all_hidden_states = torch::tensor({0.21f, 0.22f}).reshape({1, 2});

    auto* draft_model = components.fake_draft_model.get();
    if (components.executor->useStreamAsync()) {
        // Async MTP keeps the full verify width before committing the accepted prefix.
        next_draft_input.combo_tokens       = torch::tensor({1, 0, 0}, torch::kInt32);
        next_draft_input.input_lengths      = torch::tensor({3}, torch::kInt32);
        next_draft_input.last_hidden_states = target_output.all_hidden_states;
        next_draft_output.all_hidden_states =
            torch::tensor({0.21f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f}).reshape({3, 2}).to(torch::kCUDA);
    }

    components.fake_draft_model->setInputs({draft_input_1, next_draft_input});
    components.fake_draft_model->setOutputs({draft_output_1, next_draft_output});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});
    auto draft_sampler_output_1 = spec::FastTopKSamplerOutput{torch::tensor({1.0f, 0.0f, 0.0f, 0.0f}).reshape({1, 4}),
                                                              torch::tensor({0}, torch::kInt32).reshape({1, 1})};
    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4}), torch::tensor({2}, torch::kInt32).reshape({1, 1})};
    if (components.executor->useStreamAsync()) {
        next_draft_sampler_output.token_ids = next_draft_sampler_output.token_ids.to(torch::kCUDA);
        next_draft_sampler_output.all_probs = next_draft_sampler_output.all_probs.to(torch::kCUDA);
    }
    components.fake_fast_topk_sampler->setInputs({draft_output_1.logits, next_draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({draft_sampler_output_1, next_draft_sampler_output});

    auto sampler_input         = SamplerInputs{target_output.logits.clone()};
    sampler_input.logits[0][3] = BaseLogitsProcessor::neg_inf;
    auto target_sampler_output = SamplerOutput{torch::tensor({1, 2, 2}, torch::kInt32).reshape({3, 1})};
    target_sampler_output.all_probs =
        torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}).reshape({3, 4});
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({target_sampler_output});

    auto forced_accept_tokens                    = torch::tensor({{3, 0, 0}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = forced_accept_tokens;
    speculative_sampler_output.accept_tokens     = forced_accept_tokens.to(torch::kCUDA);
    // The rejection sampler initially accepts all rows. The logits processor
    // caps the final draft input length at one.
    speculative_sampler_output.accept_len_cpu = torch::tensor({3}, torch::kInt32);
    speculative_sampler_output.accept_len     = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok());
    stream->waitPendingAsyncBookkeeping();

    // The COMPACT draft must receive the final one-row input without an
    // executor-launched attention prepare from the three verify rows.
    if (components.executor->batch_stream_processor_->draftInputLayout() == mtp::DraftInputLayout::COMPACT) {
        EXPECT_EQ(draft_model->prepareAttentionCount(), 0u);
    }
    checkOutput(stream, {0, 1, 2, 1}, {1, 2}, {0.0, 0.0, 1.0, 0.0}, {0.21, 0.22});
}

TEST_F(MtpExecutorTest, testDSparkPrefillUsesCommitOnlyExecutorPolicy) {
    MtpExecutorTestConfig test_config;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.gen_num_per_cycle    = 3;
    test_config.vocab_size_override  = test_config.vocab_size;
    test_config.dspark_mask_token_id = 0;
    test_config.role_type            = RoleType::PREFILL;

    auto components = createMtpExecutorComponents(test_config);

    EXPECT_TRUE(components.executor->dspark_prefill_commit_only_);
    EXPECT_FALSE(components.executor->draft_model_);
    EXPECT_FALSE(components.executor->dspark_markov_w1_.defined());
    EXPECT_FALSE(components.executor->dspark_markov_w2_.defined());
}

TEST_F(MtpExecutorTest, testDSparkDecodeKeepsProposalAndMarkovContract) {
    MtpExecutorTestConfig test_config;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.gen_num_per_cycle    = 3;
    test_config.vocab_size_override  = test_config.vocab_size;
    test_config.dspark_mask_token_id = 0;
    test_config.role_type            = RoleType::DECODE;

    auto components = createMtpExecutorComponents(test_config);

    EXPECT_FALSE(components.executor->dspark_prefill_commit_only_);
    EXPECT_TRUE(components.executor->dspark_markov_w1_.defined());
    EXPECT_TRUE(components.executor->dspark_markov_w2_.defined());
}

TEST_F(MtpExecutorTest, testBlockDraftDecodeTriggersProfileCallbacks) {
    constexpr int         gamma = 3;
    MtpExecutorTestConfig config;
    config.vocab_size = config.vocab_size_override = 4;
    config.gen_num_per_cycle                       = gamma;
    config.sp_type                                 = SP_TYPE_DSPARK;
    config.dspark_mask_token_id                    = 0;
    config.role_type                               = RoleType::DECODE;
    auto  components                               = createMtpExecutorComponents(config);
    auto& executor                                 = *components.executor;

    int profile_starts               = 0;
    int profile_finishes             = 0;
    int profile_starts_at_proposal   = -1;
    int profile_finishes_at_proposal = -1;
    executor.setModelForwardCallbacks([&]() { ++profile_starts; }, [&]() { ++profile_finishes; });
    ASSERT_TRUE(executor.process({}).ok());
    EXPECT_EQ(profile_starts, 0);
    EXPECT_EQ(profile_finishes, 0);

    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = false;
    stream->generateConfig()->temperature = 0;
    auto sp_buffer                        = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_buffer->propose_step               = gamma;
    sp_buffer->tokens                     = torch::empty({1, 1}, torch::kInt32);
    stream->setSPOutputBuffer(sp_buffer);
    stream->specUpdate({torch::tensor({{2}}, torch::kInt32), 1, torch::Tensor(), {}, {}});

    const auto      f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto      i32 = f32.dtype(torch::kInt32);
    GptModelOutputs target_output;
    target_output.logits            = torch::ones({gamma + 1, 4}, f32);
    target_output.all_hidden_states = torch::zeros({gamma + 1, 2}, f32);
    components.fake_target_model->setMtpTargetHiddenStates(target_output.all_hidden_states);
    components.fake_target_model->setSkipInputCheck(true);
    components.fake_target_model->setOutputs({target_output});
    GptModelOutputs proposal_output;
    proposal_output.logits = torch::zeros({gamma, 4}, f32);
    proposal_output.logits.select(1, 2).fill_(1);
    components.fake_draft_model->setSkipInputCheck(true);
    components.fake_draft_model->setOutputs({proposal_output});
    components.fake_draft_model->setForwardObserver([&]() {
        profile_starts_at_proposal   = profile_starts;
        profile_finishes_at_proposal = profile_finishes;
    });
    GptModelOutputs commit_output;
    commit_output.hidden_states = torch::zeros({gamma + 1, 2}, f32);
    components.fake_draft_prefill_model->setSkipInputCheck(true);
    components.fake_draft_prefill_model->setOutputs({commit_output});

    components.fake_sampler->setInputs({SamplerInputs{target_output.logits.clone()}});
    SamplerOutput sample_output{torch::ones({gamma + 1, 1}, i32)};
    sample_output.all_probs = torch::full({gamma + 1, 4}, 0.25, f32);
    components.fake_sampler->setOutputs({sample_output});
    speculative::SpeculativeSamplerOutput accepted;
    accepted.accept_tokens_cpu = torch::ones({1, gamma + 1}, torch::kInt32);
    accepted.accept_tokens     = accepted.accept_tokens_cpu.to(torch::kCUDA);
    accepted.accept_len_cpu    = torch::tensor({1}, torch::kInt32);
    accepted.accept_len        = accepted.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({accepted});

    setupFakeModels(&executor,
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    const auto status = executor.process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok()) << status.ToString();
    if (executor.useStreamAsync()) {
        executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
    }
    EXPECT_EQ(profile_starts_at_proposal, 1);
    EXPECT_EQ(profile_finishes_at_proposal, 0);
    EXPECT_EQ(profile_starts, 1);
    EXPECT_EQ(profile_finishes, 1);
}

void MtpExecutorTest::runMainThreadWaitScenario(int gamma, bool with_processor, bool bookkeeping_already_done) {
    MtpExecutorTestConfig config;
    config.vocab_size = config.vocab_size_override = 4;
    config.gen_num_per_cycle                       = gamma;
    config.sp_type                                 = SP_TYPE_DSPARK;
    config.dspark_mask_token_id                    = 0;
    auto  components                               = createMtpExecutorComponents(config);
    auto& executor                                 = *components.executor;
    auto  stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = false;
    stream->generateConfig()->temperature = 0;
    auto sp_buffer                        = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_buffer->propose_step               = gamma;
    sp_buffer->tokens                     = torch::empty({1, 1}, torch::kInt32);
    stream->setSPOutputBuffer(sp_buffer);
    stream->specUpdate({torch::tensor({{2}}, torch::kInt32), 1, torch::Tensor(), {}, {}});
    if (with_processor) {
        stream->sampling_state_.logits_processors.push_back(
            std::make_shared<DelayedSpecProcessor>(3, stream->outputTokenLen()));
    }

    const auto      f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto      i32 = f32.dtype(torch::kInt32);
    GptModelOutputs target_output;
    target_output.logits            = torch::ones({gamma + 1, 4}, f32);
    target_output.all_hidden_states = torch::zeros({gamma + 1, 2}, f32);
    components.fake_target_model->setMtpTargetHiddenStates(target_output.all_hidden_states);
    components.fake_target_model->setSkipInputCheck(true);
    components.fake_target_model->setOutputs({target_output});
    GptModelOutputs proposal_output;
    proposal_output.logits = torch::zeros({gamma, 4}, f32);
    proposal_output.logits.select(1, 2).fill_(1);
    components.fake_draft_model->setSkipInputCheck(true);
    components.fake_draft_model->setOutputs({proposal_output});
    GptModelOutputs commit_output;
    commit_output.hidden_states = torch::zeros({gamma + 1, 2}, f32);
    components.fake_draft_prefill_model->setSkipInputCheck(true);
    components.fake_draft_prefill_model->setOutputs({commit_output});

    auto expected_logits = target_output.logits.clone();
    if (with_processor) {
        expected_logits[0][3] = BaseLogitsProcessor::neg_inf;
    }
    components.fake_sampler->setInputs({SamplerInputs{expected_logits}});
    SamplerOutput sample_output{torch::ones({gamma + 1, 1}, i32)};
    sample_output.all_probs = torch::full({gamma + 1, 4}, 0.25, f32);
    components.fake_sampler->setOutputs({sample_output});
    speculative::SpeculativeSamplerOutput accepted;
    accepted.accept_tokens_cpu = torch::ones({1, gamma + 1}, torch::kInt32);
    accepted.accept_tokens     = accepted.accept_tokens_cpu.to(torch::kCUDA);
    accepted.accept_len_cpu    = torch::tensor({1}, torch::kInt32);
    accepted.accept_len        = accepted.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({accepted});

    auto bookkeeping_done = std::make_shared<std::atomic<bool>>(false);
    // Inject after round-head preparation, so only the pre-sampling join can
    // consume this task. Completed tasks must not report their full duration.
    components.fake_target_model->setForwardObserver([&] {
        if (executor.useStreamAsync() && executor.useDropBroadSync()) {
            executor.spec_bookkeeping_runner_.launch([bookkeeping_done] {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                *bookkeeping_done = true;
            });
            if (bookkeeping_already_done) {
                executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
            }
        }
    });
    setupFakeModels(&executor,
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));
    std::list<GenerateStreamPtr> prefill_streams, decode_streams;
    executor.prepareStreams({stream}, prefill_streams, decode_streams);
    ASSERT_TRUE(prefill_streams.empty());
    ASSERT_EQ(decode_streams.size(), 1);
    ASSERT_EQ(stream->scoreLen(), gamma + 1);
    MtpMetricsCollector metrics;
    const auto          status = executor.decodeStep(decode_streams, metrics);
    ASSERT_TRUE(status.ok()) << status.ToString();
    if (executor.useStreamAsync()) {
        executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
    }
    EXPECT_EQ(stream->getCompleteTokenIds()->completeTokenIdsVec(0), (std::vector<int>{0, 1, 2, 1}));
    const auto& waits = metrics.sp_engine_collector;
    if (!executor.useStreamAsync()) {
        EXPECT_EQ(waits.main_thread_wait_bookkeeping_us, -1);
        EXPECT_EQ(waits.main_thread_wait_spec_verify_us, -1);
        return;
    }
    if (!executor.useDropBroadSync()) {
        EXPECT_EQ(waits.main_thread_wait_bookkeeping_us, 0);
    } else {
        EXPECT_TRUE(bookkeeping_done->load());
        if (bookkeeping_already_done) {
            EXPECT_LT(waits.main_thread_wait_bookkeeping_us, 100000);
        } else {
            EXPECT_GE(waits.main_thread_wait_bookkeeping_us, 100000);
        }
    }
    if (with_processor && gamma > 1) {
        EXPECT_GE(waits.main_thread_wait_spec_verify_us, 100000);
    } else {
        // Inline prepareSpeculative may take 200 ms, but is not an async wait.
        EXPECT_EQ(waits.main_thread_wait_spec_verify_us, 0);
    }
}

TEST_F(MtpExecutorTest, testMainThreadWaitBeforeAsyncVerify) {
    runMainThreadWaitScenario(3, true);
}

TEST_F(MtpExecutorTest, testMainThreadWaitBeforeInlineVerify) {
    runMainThreadWaitScenario(1, true);
}

TEST_F(MtpExecutorTest, testMainThreadWaitBeforeSamplerWithoutProcessor) {
    runMainThreadWaitScenario(3, false);
}

TEST_F(MtpExecutorTest, testMainThreadWaitExcludesCompletedBookkeepingTask) {
    runMainThreadWaitScenario(3, true, true);
}

TEST_F(MtpExecutorTest, testMainThreadWaitSkipsEmptyDecode) {
    auto                components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    MtpMetricsCollector metrics;
    ASSERT_TRUE(components.executor->decodeStep({}, metrics).ok());
    EXPECT_EQ(metrics.sp_engine_collector.main_thread_wait_bookkeeping_us, -1);
    EXPECT_EQ(metrics.sp_engine_collector.main_thread_wait_spec_verify_us, -1);
}

TEST_F(MtpExecutorTest, testDSparkGammaThreeSpecLogitsVerifyRunsOnAsyncWorker) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;

    auto components = createMtpExecutorComponents(test_config);

    GenerateStreamPtr stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = false;
    stream->generateConfig()->temperature = 0.0f;
    auto sp_buffer                        = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_buffer->propose_step               = gamma;
    sp_buffer->tokens                     = torch::empty({1, 1}, torch::kInt32);
    stream->setSPOutputBuffer(sp_buffer);

    /** PD handoff contains no draft state; decode builds proposals from the committed target anchor. */
    StreamSpecUpdateInfo spec_update_info{
        torch::tensor({{2}}, torch::kInt32), 1, torch::Tensor(), torch::Tensor(), torch::Tensor()};
    stream->specUpdate(spec_update_info);
    EXPECT_TRUE(stream->getProposeToken().empty());
    EXPECT_FALSE(stream->getProposeTokensGpu().defined());

    auto processor = std::make_shared<RejectDraftTokenSpecProcessor>(3, stream->outputTokenLen());
    stream->sampling_state_.logits_processors.push_back(processor);
    const auto main_thread_id = std::this_thread::get_id();

    GptModelInputs target_input;
    target_input.combo_tokens      = torch::tensor({2, 2, 1, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({gamma + 1}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    target_input.lm_output_indexes = torch::arange(0, gamma + 1, torch::kInt32);

    GptModelOutputs target_output;
    target_output.logits =
        torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f, 0.2f, 0.2f, 0.6f, 0.1f, 0.1f, 0.7f, 0.1f, 0.1f, 0.1f})
            .reshape({gamma + 1, vocab_size})
            .to(torch::kCUDA);
    auto target_aux_features =
        torch::arange(0, 2 * (gamma + 1), torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA))
            .reshape({gamma + 1, 2});
    target_output.all_hidden_states = target_aux_features;
    components.fake_target_model->setMtpTargetHiddenStates(target_aux_features);
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    auto sampler_input         = SamplerInputs{target_output.logits.clone()};
    sampler_input.logits[0][3] = BaseLogitsProcessor::neg_inf;
    SamplerOutput target_sampler_output{torch::tensor({1, 2, 1, 0}, torch::kInt32).reshape({gamma + 1, 1})};
    target_sampler_output.all_probs = torch::eye(vocab_size, torch::kFloat32).to(torch::kCUDA);

    speculative::SpeculativeSamplerOutput speculative_sampler_output;
    speculative_sampler_output.accept_tokens_cpu = torch::tensor({{1, 0, 0, 0}}, torch::kInt32);
    speculative_sampler_output.accept_tokens     = speculative_sampler_output.accept_tokens_cpu.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({1}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    // Round-head propose call: fixed-width block anchored on the stream's
    // current last token at its own position (committed_end = seq_len - 1),
    // no feature input.
    GptModelInputs draft_input;
    draft_input.combo_tokens      = torch::tensor({2, 0, 0}, torch::kInt32);
    draft_input.input_lengths     = torch::tensor({gamma}, torch::kInt32);
    draft_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    draft_input.lm_output_indexes = torch::arange(0, gamma, torch::kInt32);

    /** COMMIT writes dense verify features; the next prefix excludes rejected rows. */
    GptModelInputs commit_input;
    commit_input.combo_tokens       = target_input.combo_tokens;
    commit_input.input_lengths      = torch::tensor({gamma + 1}, torch::kInt32);
    commit_input.prefix_lengths     = torch::tensor({2}, torch::kInt32);
    commit_input.lm_output_indexes  = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    commit_input.last_hidden_states = target_aux_features;

    GptModelOutputs commit_output;
    commit_output.hidden_states = torch::zeros({gamma + 1, 2}, torch::kFloat32).to(torch::kCUDA);

    GptModelOutputs draft_output;
    draft_output.logits = torch::tensor({0.1f, 0.2f, 0.9f, 0.3f, 0.1f, 0.8f, 0.2f, 0.3f, 0.1f, 0.2f, 0.3f, 0.9f})
                              .reshape({gamma, vocab_size})
                              .to(torch::kCUDA);
    components.fake_draft_model->setInputs({draft_input});
    components.fake_draft_model->setOutputs({draft_output});
    components.fake_draft_model->expectTargetVerify(true);
    components.fake_draft_prefill_model->setInputs({commit_input});
    components.fake_draft_prefill_model->setOutputs({commit_output});
    components.fake_draft_prefill_model->expectTargetVerify(true);

    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({target_sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_NE(std::thread::id(), processor->invocationThreadId());
    EXPECT_NE(main_thread_id, processor->invocationThreadId());
    EXPECT_EQ((std::vector<int32_t>{2, 1, 3}), processor->observedDraftTokens());
}

TEST_F(MtpExecutorTest, testDSparkDraftUsesFlashInferSamplingAndReturnsExactQ) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = true;
    stream->generateConfig()->top_k       = 0;
    stream->generateConfig()->top_p       = 1.0f;
    stream->generateConfig()->temperature = 0.5f;
    StreamGroups stream_groups({stream});

    auto base_logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f, 0.2f, 0.7f, 0.1f, 0.0f, -0.1f})
                           .reshape({1, gamma, vocab_size})
                           .to(torch::kCUDA);
    auto anchors       = torch::tensor({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto padded_logits = torch::cat(
        {base_logits.reshape({gamma, vocab_size}),
         torch::full({gamma, 3}, 1000.0f, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA))},
        1);

    auto output = components.executor->sampleDSparkDraft(stream_groups, padded_logits, anchors);

    ASSERT_TRUE(output.token_ids.is_cuda());
    ASSERT_EQ((std::vector<int64_t>{1, gamma}), output.token_ids.sizes().vec());
    ASSERT_TRUE(output.all_probs.is_cuda());
    ASSERT_EQ((std::vector<int64_t>{1, gamma, vocab_size}), output.all_probs.sizes().vec());
    EXPECT_FALSE(output.token_ids_are_point_mass);
    EXPECT_TRUE(torch::allclose(output.all_probs, torch::softmax(base_logits / 0.5f, -1), 1e-5, 1e-6));
    auto sampled_q = output.all_probs.gather(2, output.token_ids.to(torch::kLong).unsqueeze(-1));
    EXPECT_TRUE(sampled_q.gt(0).all().item<bool>());
}

// The confidence head scores the same (proposal hidden, previous-token Markov
// embedding) pair the Markov bias consumes.  Tokens must be unaffected and the
// per-position acceptance rate must match sigmoid(dot / T) evaluated from the
// sampled chain.
TEST_F(MtpExecutorTest, testDSparkConfidenceHeadMatchesReferenceAndKeepsTokens) {
    constexpr int32_t gamma       = 3;
    constexpr int32_t vocab_size  = 4;
    constexpr int32_t hidden_dim  = 4;
    constexpr int32_t markov_rank = 2;
    constexpr double  temperature = 0.75;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample = false;
    StreamGroups stream_groups({stream});

    auto cuda_float = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto cuda_int   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    auto base_logits =
        torch::tensor({0.1f, 0.2f, 0.9f, 0.3f, 0.4f, 0.1f, 0.2f, 0.7f, 0.2f, 0.3f, 0.1f, 0.8f}, cuda_float)
            .reshape({gamma, vocab_size});
    auto anchors = torch::tensor({1}, cuda_int);
    auto hidden  = torch::arange(0, gamma * hidden_dim, cuda_float).reshape({gamma, hidden_dim}) / 8.0f;

    auto markov_w1 = torch::arange(0, vocab_size * markov_rank, cuda_float).reshape({vocab_size, markov_rank}) / 16.0f;
    auto markov_w2 = torch::arange(0, vocab_size * markov_rank, cuda_float).reshape({vocab_size, markov_rank}) / 32.0f;
    auto confidence_head_w =
        (torch::arange(0, hidden_dim + markov_rank, cuda_float).reshape({1, hidden_dim + markov_rank}) - 3.0f) / 8.0f;

    components.executor->dspark_markov_w1_              = markov_w1;
    components.executor->dspark_markov_w2_              = markov_w2;
    components.executor->dspark_confidence_head_        = confidence_head_w;
    components.executor->dspark_confidence_temperature_ = temperature;

    auto hidden_logits = hidden.mm(confidence_head_w.narrow(1, 0, hidden_dim).transpose(0, 1));
    auto output        = components.executor->sampleDSparkDraft(stream_groups, base_logits, anchors, hidden_logits);

    ASSERT_TRUE(output.confidence_rates.defined());
    EXPECT_TRUE(output.confidence_rates.is_cuda());
    EXPECT_EQ(torch::kFloat32, output.confidence_rates.scalar_type());
    EXPECT_EQ((std::vector<int64_t>{1, gamma}), output.confidence_rates.sizes().vec());

    // Tokens stay greedy-argmax regardless of the confidence head.
    EXPECT_TRUE(torch::equal(output.token_ids.cpu(), torch::tensor({{2, 3, 3}}, torch::kInt32)));

    // Rebuild the sampled chain the walk used: step 0 is conditioned on the
    // anchor, step s>0 on the token sampled at s-1 (no d2t remap here).
    auto w_hidden = confidence_head_w.reshape({-1}).narrow(0, 0, hidden_dim).reshape({hidden_dim, 1});
    auto w_markov = confidence_head_w.reshape({-1}).narrow(0, hidden_dim, markov_rank).reshape({markov_rank, 1});
    auto tokens   = output.token_ids.to(torch::kLong).reshape({gamma});
    auto previous = anchors.to(torch::kLong).reshape({1});
    for (int32_t step = 0; step < gamma; ++step) {
        auto embedding   = markov_w1.index_select(0, previous);
        auto markov_part = embedding.mm(w_markov);
        auto logit       = hidden.select(0, step).reshape({1, hidden_dim}).mm(w_hidden) + markov_part;
        auto expected    = torch::sigmoid((logit / temperature).clamp(-60.0, 60.0)).reshape({});
        EXPECT_TRUE(torch::allclose(output.confidence_rates[0][step], expected, 1e-6, 1e-6))
            << "step " << step << " got " << output.confidence_rates[0][step].item<float>() << " expected "
            << expected.item<float>();
        previous = tokens.select(0, step).reshape({1});
    }
    // Without the head the sampler must not fabricate predictions, and the
    // executor only forwards the projected hidden when the weight is loaded.
    components.executor->dspark_confidence_head_ = torch::Tensor();
    auto plain = components.executor->sampleDSparkDraft(stream_groups, base_logits, anchors);
    EXPECT_FALSE(plain.confidence_rates.defined());
}

TEST_F(MtpExecutorTest, testDSparkDraftAppliesRequestTopKAndTopPToSampledQ) {
    constexpr int32_t     gamma = 2, vocab_size = 4;
    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);
    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = true;
    stream->generateConfig()->temperature = 1.0f;
    StreamGroups stream_groups({stream});

    auto logits      = torch::tensor({2.0f, 1.0f, 0.0f, -1.0f}, torch::kFloat32).to(torch::kCUDA);
    auto base_logits = logits.repeat({gamma, 1});
    auto anchors     = torch::tensor({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto full_q      = torch::softmax(logits, -1);
    auto expected    = full_q.clone();
    expected.slice(0, 2).zero_();
    expected.div_(expected.sum());

    for (const auto& [top_k, top_p] : std::vector<std::pair<int, float>>{{0, 0.8f}, {2, 1.0f}, {2, 0.8f}}) {
        stream->generateConfig()->top_k = top_k;
        stream->generateConfig()->top_p = top_p;
        auto output                     = components.executor->sampleDSparkDraft(stream_groups, base_logits, anchors);
        EXPECT_TRUE(torch::allclose(output.all_probs[0][0], expected, 1e-5, 1e-6));
        EXPECT_TRUE(torch::allclose(output.all_probs[0][1], expected, 1e-5, 1e-6));
        EXPECT_TRUE(output.token_ids.lt(2).all().item<bool>());
    }

    // Joint filtering uses top-p on the original distribution: top-k first
    // would rescale 0.5 to 0.625 and incorrectly remove the second token.
    stream->generateConfig()->top_k = 2;
    stream->generateConfig()->top_p = 0.55f;
    auto joint_logits =
        torch::tensor({std::log(0.5f), std::log(0.3f), std::log(0.19f), std::log(0.01f)}, torch::kFloat32)
            .to(torch::kCUDA)
            .repeat({gamma, 1});
    auto joint_output   = components.executor->sampleDSparkDraft(stream_groups, joint_logits, anchors);
    auto joint_expected = torch::tensor({0.625f, 0.375f, 0.0f, 0.0f}, torch::kFloat32).to(torch::kCUDA);
    EXPECT_TRUE(torch::allclose(joint_output.all_probs[0][0], joint_expected, 1e-5, 1e-6));
    EXPECT_TRUE(torch::allclose(joint_output.all_probs[0][1], joint_expected, 1e-5, 1e-6));
    EXPECT_TRUE(joint_output.token_ids.lt(2).all().item<bool>());

    // A probability tied at the top-k or top-p cutoff remains in the support.
    auto tied_logits = torch::tensor({std::log(0.4f), std::log(0.3f), std::log(0.3f), std::log(0.01f)}, torch::kFloat32)
                           .to(torch::kCUDA)
                           .repeat({gamma, 1});
    auto tied_expected = torch::tensor({0.4f, 0.3f, 0.3f, 0.0f}, torch::kFloat32).to(torch::kCUDA);
    for (const auto& [top_k, top_p] : std::vector<std::pair<int, float>>{{2, 1.0f}, {0, 0.68f}}) {
        stream->generateConfig()->top_k = top_k;
        stream->generateConfig()->top_p = top_p;
        auto tied_output                = components.executor->sampleDSparkDraft(stream_groups, tied_logits, anchors);
        EXPECT_TRUE(torch::allclose(tied_output.all_probs[0][0], tied_expected, 1e-5, 1e-6));
        EXPECT_TRUE(torch::allclose(tied_output.all_probs[0][1], tied_expected, 1e-5, 1e-6));
        EXPECT_TRUE(tied_output.token_ids.lt(3).all().item<bool>());
    }

    stream->generateConfig()->top_k = 0;
    stream->generateConfig()->top_p = 0.5f;
    auto boundary_logits            = torch::tensor({0.0f, -std::log(2.0f), -std::log(2.0f), -100.0f}, torch::kFloat32)
                               .to(torch::kCUDA)
                               .repeat({gamma, 1});
    auto boundary_output   = components.executor->sampleDSparkDraft(stream_groups, boundary_logits, anchors);
    auto boundary_expected = torch::tensor({1.0f, 0.0f, 0.0f, 0.0f}, torch::kFloat32).to(torch::kCUDA);
    EXPECT_TRUE(torch::allclose(boundary_output.all_probs[0][0], boundary_expected, 1e-5, 1e-6));
    EXPECT_TRUE(torch::allclose(boundary_output.all_probs[0][1], boundary_expected, 1e-5, 1e-6));
}

TEST_F(MtpExecutorTest, testDSparkDraftZeroTemperatureUsesClampedFullSoftmaxQ) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = true;
    stream->generateConfig()->top_k       = 0;
    stream->generateConfig()->top_p       = 0.8f;
    stream->generateConfig()->temperature = 0.0f;
    StreamGroups stream_groups({stream});

    auto base_logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.2f, 0.4f, 0.3f})
                           .reshape({1, gamma, vocab_size})
                           .to(torch::kCUDA);
    auto anchors = torch::tensor({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto output =
        components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({gamma, vocab_size}), anchors);

    ASSERT_FALSE(output.token_ids_are_point_mass);
    ASSERT_EQ((std::vector<int64_t>{1, gamma, vocab_size}), output.all_probs.sizes().vec());
    auto expected_q = torch::softmax(base_logits / 1.0e-6f, -1);
    EXPECT_TRUE(torch::allclose(output.all_probs, expected_q));
    EXPECT_TRUE(torch::isfinite(output.all_probs).all().item<bool>());
    EXPECT_TRUE(torch::allclose(output.all_probs.sum(-1).cpu(), torch::ones({1, gamma})));
    EXPECT_TRUE(torch::equal(output.token_ids.cpu(), expected_q.argmax(-1).to(torch::kInt32).cpu()));
}

TEST_F(MtpExecutorTest, testDSparkDraftGreedyRequestsTakePointMassArgmaxTokens) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto base_logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.2f, 0.4f, 0.3f})
                           .reshape({1, gamma, vocab_size})
                           .to(torch::kCUDA);
    auto anchors    = torch::tensor({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto expected_q = torch::softmax(base_logits / 1.0e-6f, -1);

    // do_sample=false is greedy even with a hot request temperature: the target
    // takes its argmax and acceptance requires an exact token match, so the
    // all-greedy batch skips dense q and returns first-argmax proposals.
    {
        auto stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        stream->generateConfig()->do_sample   = false;
        stream->generateConfig()->temperature = 1.0f;
        StreamGroups stream_groups({stream});

        auto output =
            components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({gamma, vocab_size}), anchors);
        EXPECT_TRUE(output.token_ids_are_point_mass);
        EXPECT_FALSE(output.all_probs.defined());
        EXPECT_TRUE(torch::equal(output.token_ids.cpu(), expected_q.argmax(-1).to(torch::kInt32).cpu()));
    }

    // top_k=1 is greedy as well regardless of do_sample/temperature.
    {
        auto stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        stream->generateConfig()->do_sample   = true;
        stream->generateConfig()->top_k       = 1;
        stream->generateConfig()->temperature = 0.7f;
        StreamGroups stream_groups({stream});

        auto output =
            components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({gamma, vocab_size}), anchors);
        EXPECT_TRUE(output.token_ids_are_point_mass);
        EXPECT_FALSE(output.all_probs.defined());
        EXPECT_TRUE(torch::equal(output.token_ids.cpu(), expected_q.argmax(-1).to(torch::kInt32).cpu()));
    }
}

TEST_F(MtpExecutorTest, testDSparkDraftTiesStillUseNormalTargetVerification) {
    constexpr int32_t     gamma = 3, vocab_size = 4;
    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);
    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample = false;
    StreamGroups stream_groups({stream});
    auto         cuda_float = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto         cuda_int   = cuda_float.dtype(torch::kInt32);
    auto         logits     = torch::zeros({gamma, vocab_size}, cuda_float);
    auto         anchors    = torch::zeros({1}, cuda_int);
    auto         draft      = components.executor->sampleDSparkDraft(stream_groups, logits, anchors);
    ASSERT_TRUE(draft.token_ids_are_point_mass);
    ASSERT_FALSE(draft.all_probs.defined());
    EXPECT_TRUE(draft.token_ids.eq(0).all().item<bool>());
    // Tiny-T softmax is uniform at this tie, so it is not the new point mass.
    EXPECT_TRUE(torch::allclose(torch::softmax(logits / 1.0e-6f, -1), torch::full_like(logits, 0.25f)));
    spec::SpeculativeSampler verifier(torch::Tensor(), gamma);
    for (int rejected : {0, 1, gamma}) {
        SCOPED_TRACE(rejected);
        SamplerOutput target;
        target.token_ids              = torch::zeros({gamma + 1, 1}, cuda_int);
        target.token_ids[rejected][0] = 2;
        target.all_probs              = torch::zeros({1, gamma + 1, vocab_size}, cuda_float)
                               .scatter_(2, target.token_ids.to(torch::kLong).reshape({1, gamma + 1, 1}), 1.0f);
        auto verified = verifier.forward({stream}, draft, target);
        EXPECT_EQ(verified.accept_len.cpu()[0].item<int32_t>(), rejected + 1);
        auto expected         = torch::zeros({1, gamma + 1}, torch::kInt32);
        expected[0][rejected] = 2;
        EXPECT_TRUE(torch::equal(verified.accept_tokens.cpu(), expected));
    }
}

TEST_F(MtpExecutorTest, testSpeculativeSamplerForceAcceptMaskPreservesUnforcedRows) {
    constexpr int32_t     gamma = 2, vocab_size = 4;
    MtpExecutorTestConfig test_config;
    test_config.vocab_size        = vocab_size;
    test_config.gen_num_per_cycle = gamma;
    auto components               = createMtpExecutorComponents(test_config);
    auto forced =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto normal =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    forced->generateConfig()->do_sample       = false;
    normal->generateConfig()->do_sample       = false;
    forced->generateConfig()->force_sp_accept = true;
    auto          cuda_int                    = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    SamplerOutput draft;
    draft.token_ids                = torch::tensor({1, 3, 1, 3}, cuda_int).reshape({2, gamma});
    draft.token_ids_are_point_mass = true;
    SamplerOutput target;
    target.token_ids = torch::full({2 * (gamma + 1), 2}, 99, cuda_int);
    target.token_ids.select(1, 1).copy_(torch::tensor({2, 2, 0, 2, 2, 0}, cuda_int));
    target.all_probs                = torch::empty({2, gamma + 1, vocab_size}, cuda_int.dtype(torch::kFloat32));
    target.token_ids_are_point_mass = true;
    spec::SpeculativeSampler verifier(torch::Tensor(), gamma);
    auto                     output = verifier.forward({forced, normal}, draft, target);
    EXPECT_TRUE(torch::equal(output.accept_len.cpu(), torch::tensor({3, 1}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(output.accept_tokens.cpu(), torch::tensor({{1, 3, 0}, {2, 0, 0}}, torch::kInt32)));
}

TEST_F(MtpExecutorTest, testDSparkDraftMixedBatchKeepsDenseQForStochasticRow) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto base_logits = torch::tensor({0.1f, 0.4f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.2f, 0.4f, 0.3f,
                                      0.2f, 0.5f, 0.1f, 0.4f, 0.3f, 0.1f, 0.2f, 0.6f, 0.4f, 0.2f, 0.5f, 0.1f})
                           .reshape({2, gamma, vocab_size})
                           .to(torch::kCUDA);
    auto anchors = torch::tensor({1, 2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto greedy_stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    greedy_stream->generateConfig()->do_sample = false;
    auto stochastic_stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stochastic_stream->generateConfig()->do_sample   = true;
    stochastic_stream->generateConfig()->top_k       = 0;
    stochastic_stream->generateConfig()->temperature = 0.5f;
    StreamGroups stream_groups({greedy_stream, stochastic_stream});

    auto output =
        components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({2 * gamma, vocab_size}), anchors);
    // One stochastic row keeps the whole batch on the dense-q contract.
    EXPECT_FALSE(output.token_ids_are_point_mass);
    ASSERT_TRUE(output.all_probs.defined());
    EXPECT_EQ((std::vector<int64_t>{2, gamma, vocab_size}), output.all_probs.sizes().vec());
    // The greedy row retains the dense tiny-T distribution, including ties.
    EXPECT_TRUE(torch::allclose(output.all_probs.select(0, 0), torch::softmax(base_logits.select(0, 0) / 1.0e-6f, -1)));
    EXPECT_FLOAT_EQ(output.all_probs[0][0][1].item<float>(), 0.5f);
    EXPECT_FLOAT_EQ(output.all_probs[0][0][3].item<float>(), 0.5f);
    EXPECT_TRUE(output.all_probs.select(0, 0).isfinite().all().item<bool>());
    // Stochastic row 1 uses the request temperature.
    EXPECT_TRUE(torch::allclose(
        output.all_probs.select(0, 1), torch::softmax(base_logits.select(0, 1) / 0.5f, -1), 1e-5, 1e-6));
}

TEST_F(MtpExecutorTest, testDSparkDraftUsesDenseSequentialMarkovDistribution) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;
    constexpr float   top_p      = 0.7f;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = true;
    stream->generateConfig()->top_k       = 0;
    stream->generateConfig()->top_p       = top_p;
    stream->generateConfig()->temperature = 1.0f;
    StreamGroups stream_groups({stream});

    auto cuda_options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto markov_w1 = torch::tensor({0.0f, 0.4f, 0.8f, 1.2f}, torch::kFloat32).reshape({vocab_size, 1}).to(torch::kCUDA);
    auto markov_w2 =
        torch::tensor({-0.5f, -0.1f, 0.3f, 0.7f}, torch::kFloat32).reshape({vocab_size, 1}).to(torch::kCUDA);
    components.executor->dspark_markov_w1_ = markov_w1;
    components.executor->dspark_markov_w2_ = markov_w2;

    auto base_logits = torch::tensor({-10.0f, -10.0f, -10.0f, 10.0f, 0.1f, 0.4f, 0.3f, 0.2f, 0.2f, 0.1f, 0.4f, 0.3f})
                           .reshape({1, gamma, vocab_size})
                           .to(cuda_options);
    auto anchors = torch::tensor({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto output =
        components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({gamma, vocab_size}), anchors);

    ASSERT_EQ((std::vector<int64_t>{1, gamma, vocab_size}), output.all_probs.sizes().vec());
    ASSERT_EQ(output.token_ids[0][0].item<int32_t>(), 3);
    auto previous_tokens = anchors.to(torch::kLong);
    for (int64_t step = 0; step < gamma; ++step) {
        auto markov_bias = torch::mm(markov_w1.index_select(0, previous_tokens), markov_w2.transpose(0, 1));
        auto raw_probs   = torch::softmax(base_logits.select(1, step) + markov_bias, -1);
        if (step == 1) {
            auto anchor_bias =
                torch::mm(markov_w1.index_select(0, anchors.to(torch::kLong)), markov_w2.transpose(0, 1));
            EXPECT_FALSE(torch::allclose(raw_probs, torch::softmax(base_logits.select(1, step) + anchor_bias, -1)));
        }
        auto actual_q   = output.all_probs.select(1, step);
        auto sorted     = raw_probs.sort(-1, true);
        auto values     = std::get<0>(sorted);
        auto nucleus    = values.cumsum(-1).sub(values).lt(top_p);
        auto cutoff     = values.masked_fill(~nucleus, std::numeric_limits<float>::infinity()).amin(-1, true);
        auto keep       = values.ge(cutoff);
        auto expected_q = torch::zeros_like(raw_probs).scatter_(1, std::get<1>(sorted), values.masked_fill(~keep, 0.0));
        expected_q.div_(expected_q.sum(-1, true));
        EXPECT_TRUE(torch::allclose(actual_q, expected_q, 1e-5, 1e-6));
        EXPECT_EQ(actual_q.gt(0).sum().item<int64_t>(), expected_q.gt(0).sum().item<int64_t>());
        auto sampled_token = output.token_ids.select(1, step).to(torch::kLong);
        EXPECT_TRUE(actual_q.gather(1, sampled_token.unsqueeze(1)).gt(0).all().item<bool>());
        previous_tokens = std::move(sampled_token);
    }
}

TEST_F(MtpExecutorTest, testDSparkBFloat16MarkovUsesPreviousProposalAtGammaFiveAndSeven) {
    constexpr int32_t batch_size = 2;
    constexpr int32_t vocab_size = 5;
    for (const int32_t gamma : {5, 7}) {
        SCOPED_TRACE(gamma);
        MtpExecutorTestConfig test_config;
        test_config.vocab_size           = vocab_size;
        test_config.gen_num_per_cycle    = gamma;
        test_config.vocab_size_override  = vocab_size;
        test_config.sp_type              = SP_TYPE_DSPARK;
        test_config.dspark_mask_token_id = 0;
        auto components                  = createMtpExecutorComponents(test_config);

        auto first_stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        first_stream->generateConfig()->do_sample   = true;
        first_stream->generateConfig()->top_k       = 0;
        first_stream->generateConfig()->top_p       = 0.4f;
        first_stream->generateConfig()->temperature = 0.7f;
        auto second_stream                          = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {1, 2});
        second_stream->generateConfig()->do_sample   = true;
        second_stream->generateConfig()->top_k       = 0;
        second_stream->generateConfig()->top_p       = 0.9f;
        second_stream->generateConfig()->temperature = 1.7f;
        StreamGroups stream_groups({first_stream, second_stream});

        auto markov_w1 =
            torch::tensor({0.0f, 0.3f, 0.6f, 0.9f, 1.2f}, torch::kBFloat16).reshape({vocab_size, 1}).to(torch::kCUDA);
        auto markov_w2 =
            torch::tensor({-0.4f, -0.2f, 0.0f, 0.2f, 0.4f}, torch::kBFloat16).reshape({vocab_size, 1}).to(torch::kCUDA);
        components.executor->dspark_markov_w1_ = markov_w1;
        components.executor->dspark_markov_w2_ = markov_w2;

        auto base_logits = torch::zeros({batch_size, gamma, vocab_size},
                                        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        // Make the first proposal a different, effectively deterministic token
        // for both streams, so step one must not keep conditioning on anchors.
        base_logits.select(1, 0).select(1, 2).fill_(40.0f);
        auto anchors = torch::tensor({0, 1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

        auto output = components.executor->sampleDSparkDraft(
            stream_groups, base_logits.reshape({batch_size * gamma, vocab_size}), anchors);

        ASSERT_EQ((std::vector<int64_t>{batch_size, gamma, vocab_size}), output.all_probs.sizes().vec());
        EXPECT_EQ((std::vector<int32_t>{2, 2}), toVec<int32_t>(output.token_ids.select(1, 0).cpu()));
        EXPECT_TRUE(torch::allclose(output.all_probs.sum(-1).cpu(), torch::ones({batch_size, gamma})));

        auto previous_tokens = anchors.to(torch::kLong);
        auto temperatures =
            torch::tensor({0.7f, 1.7f}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA))
                .unsqueeze(1);
        auto top_ps               = torch::tensor({0.4f, 0.9f}, temperatures.options()).unsqueeze(1);
        auto nucleus_distribution = [&top_ps](const torch::Tensor& raw_probs) {
            auto sorted  = raw_probs.sort(-1, true);
            auto values  = std::get<0>(sorted);
            auto nucleus = values.cumsum(-1).sub(values).lt(top_ps);
            auto cutoff  = values.masked_fill(~nucleus, std::numeric_limits<float>::infinity()).amin(-1, true);
            auto keep    = values.ge(cutoff);
            auto probs = torch::zeros_like(raw_probs).scatter_(1, std::get<1>(sorted), values.masked_fill(~keep, 0.0));
            return probs.div(probs.sum(-1, true));
        };
        for (int64_t step = 0; step < gamma; ++step) {
            // The noncompact path accumulates BF16 operands into FP32 bias.
            // Promote before mm so the oracle does not round the result to BF16.
            auto markov_bias = torch::mm(markov_w1.index_select(0, previous_tokens).to(torch::kFloat32),
                                         markov_w2.to(torch::kFloat32).transpose(0, 1));
            auto expected_q =
                nucleus_distribution(torch::softmax((base_logits.select(1, step) + markov_bias) / temperatures, -1));
            EXPECT_TRUE(torch::allclose(output.all_probs.select(1, step), expected_q, 1e-5, 1e-6));
            if (step == 1) {
                auto anchor_bias = torch::mm(markov_w1.index_select(0, anchors.to(torch::kLong)).to(torch::kFloat32),
                                             markov_w2.to(torch::kFloat32).transpose(0, 1));
                auto anchor_q = nucleus_distribution(
                    torch::softmax((base_logits.select(1, step) + anchor_bias) / temperatures, -1));
                EXPECT_FALSE(torch::allclose(expected_q, anchor_q));
            }
            auto actual_q = output.all_probs.select(1, step);
            EXPECT_EQ(actual_q.gt(0).sum().item<int64_t>(), expected_q.gt(0).sum().item<int64_t>());
            auto sampled = output.token_ids.select(1, step).to(torch::kLong);
            EXPECT_TRUE(actual_q.gather(1, sampled.unsqueeze(1)).gt(0).all().item<bool>());
            previous_tokens = std::move(sampled);
        }
    }
}

TEST_F(MtpExecutorTest, testDSparkReducedVocabFeedsMappedTargetTokenIntoMarkovChain) {
    constexpr int32_t gamma             = 2;
    constexpr int32_t draft_vocab_size  = 3;
    constexpr int32_t target_vocab_size = 6;

    const auto cuda_float = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto       d2t        = torch::tensor({1, 3, 5}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    spec::SpeculativeSampler sampler(d2t, gamma);

    auto base_logits = torch::tensor({-100.0f, -100.0f, 100.0f, 0.0f, 0.0f, 0.0f}, torch::kFloat32)
                           .reshape({gamma, draft_vocab_size})
                           .to(torch::kCUDA);
    auto anchors     = torch::tensor({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto temperature = torch::ones({1}, cuda_float);
    auto markov_w1   = torch::tensor({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}, torch::kFloat32)
                         .reshape({target_vocab_size, 1})
                         .to(torch::kCUDA);
    auto markov_w2 =
        torch::tensor({-100.0f, 0.0f, 100.0f}, torch::kFloat32).reshape({draft_vocab_size, 1}).to(torch::kCUDA);

    auto output =
        sampler.sampleDSparkDraft(base_logits, anchors, temperature, markov_w1, markov_w2, draft_vocab_size, false);

    EXPECT_EQ((std::vector<int32_t>{5, 5}), toVec<int32_t>(output.token_ids.cpu()));
    auto expected_second_q = torch::softmax(torch::tensor({-100.0f, 0.0f, 100.0f}), -1);
    EXPECT_TRUE(torch::allclose(output.all_probs[0][1].cpu(), expected_second_q));

    // The all-greedy point-mass path runs the same d2t-mapped Markov chain
    // without materializing q: identical tokens, no all_probs.
    auto point_mass_output =
        sampler.sampleDSparkDraft(base_logits, anchors, temperature, markov_w1, markov_w2, draft_vocab_size, true);
    EXPECT_TRUE(point_mass_output.token_ids_are_point_mass);
    EXPECT_FALSE(point_mass_output.all_probs.defined());
    EXPECT_EQ((std::vector<int32_t>{5, 5}), toVec<int32_t>(point_mass_output.token_ids.cpu()));
}

TEST_F(MtpExecutorTest, testDSparkForceTopKMapsDraftDistributionToVocabulary) {
    namespace spec                 = rtp_llm::speculative;
    constexpr int32_t        gamma = 2, draft_vocab = 4, target_vocab = 8;
    auto                     d2t = torch::tensor({1, 3, 5, 7}, torch::kInt64).to(torch::kCUDA);
    spec::SpeculativeSampler sampler(d2t, gamma);
    auto                     logits = torch::tensor({0.0f, 4.0f, 1.0f, 3.0f, 5.0f, 0.0f, 4.0f, 1.0f}, torch::kFloat32)
                      .reshape({gamma, draft_vocab})
                      .to(torch::kCUDA);
    auto anchors     = torch::tensor({0}, torch::kInt32).to(torch::kCUDA);
    auto temperature = torch::ones({1}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    auto markov_w1   = torch::zeros({target_vocab, 1}, temperature.options());
    auto markov_w2   = torch::zeros({draft_vocab, 1}, temperature.options());
    auto output =
        sampler.sampleDSparkDraft(logits, anchors, temperature, {}, {}, markov_w1, markov_w2, draft_vocab, false, 2);
    auto q               = output.all_probs.cpu().contiguous();
    auto ids             = toVec<int32_t>(output.token_ids.cpu());
    auto expected_first  = torch::softmax(torch::tensor({4.0f, 3.0f}), -1);
    auto expected_second = torch::softmax(torch::tensor({5.0f, 4.0f}), -1);
    EXPECT_NEAR(q[0][0][1].item<float>(), expected_first[0].item<float>(), 1e-5f);
    EXPECT_NEAR(q[0][0][3].item<float>(), expected_first[1].item<float>(), 1e-5f);
    EXPECT_NEAR(q[0][1][0].item<float>(), expected_second[0].item<float>(), 1e-5f);
    EXPECT_NEAR(q[0][1][2].item<float>(), expected_second[1].item<float>(), 1e-5f);
    EXPECT_EQ(q[0][0][0].item<float>(), 0.0f);
    EXPECT_EQ(q[0][0][2].item<float>(), 0.0f);
    EXPECT_EQ(q[0][1][1].item<float>(), 0.0f);
    EXPECT_EQ(q[0][1][3].item<float>(), 0.0f);
    EXPECT_TRUE(ids[0] == 3 || ids[0] == 7);
    EXPECT_TRUE(ids[1] == 1 || ids[1] == 5);
}

#if USING_CUDA
TEST_F(MtpExecutorTest, testDSparkForceTopK4096PreservesFullVocabularyQ) {
    const auto* properties = at::cuda::getDeviceProperties(0);
    if (properties->major != 10 || (properties->minor != 0 && properties->minor != 3)) {
        GTEST_SKIP() << "DeepSelect FP32 K4096 requires SM100 or SM103";
    }
    constexpr int64_t  batch = 2, vocab = 8192;
    std::vector<float> values(batch * vocab, -30.0f);
    values[7]                            = 3.0f;
    values[111]                          = 3.0f;
    values[4097]                         = 2.0f;
    values[vocab]                        = 5.0f;
    values[vocab + 1]                    = 4.0f;
    values[vocab + 2]                    = 3.0f;
    auto                     f32         = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto                     logits      = torch::tensor(values).reshape({batch, vocab}).to(torch::kCUDA);
    auto                     anchors     = torch::zeros({batch}, f32.dtype(torch::kInt32));
    auto                     temperature = torch::tensor({1.0f, 2.0f}, torch::kFloat32).to(torch::kCUDA);
    auto                     top_p       = torch::full({batch}, 0.75f, f32);
    auto                     markov      = torch::zeros({vocab, 1}, f32.dtype(torch::kBFloat16));
    spec::SpeculativeSampler sampler(torch::Tensor(), 1);

    std::vector<float> expected_values(batch * vocab, 0.0f);
    expected_values[7] = expected_values[111] = 0.5f;
    expected_values[vocab]                    = 0.62245933f;
    expected_values[vocab + 1]                = 0.37754067f;
    auto expected                             = torch::tensor(expected_values).reshape({batch, vocab}).to(torch::kCUDA);
    auto output =
        sampler.sampleDSparkDraft(logits, anchors, temperature, {}, top_p, markov, markov, vocab, false, 4096);
    ASSERT_TRUE(output.all_probs_indices.defined());
    EXPECT_EQ(output.all_probs.size(2), 4096);
    auto dense_q = torch::zeros_like(expected).scatter_(
        1, output.all_probs_indices.select(1, 0).to(torch::kLong), output.all_probs.select(1, 0));
    EXPECT_TRUE(torch::allclose(dense_q, expected, 1e-5, 1e-6));
    auto tokens = toVec<int32_t>(output.token_ids.cpu());
    EXPECT_TRUE(tokens[0] == 7 || tokens[0] == 111);
    EXPECT_TRUE(tokens[1] == 0 || tokens[1] == 1);

    auto top_k = torch::full({batch}, 2, f32.dtype(torch::kInt32));
    auto explicit_k =
        sampler.sampleDSparkDraft(logits, anchors, temperature, top_k, top_p, markov, markov, vocab, false, 4096);
    ASSERT_TRUE(explicit_k.all_probs_indices.defined());
    auto explicit_dense_q = torch::zeros_like(expected).scatter_(
        1, explicit_k.all_probs_indices.select(1, 0).to(torch::kLong), explicit_k.all_probs.select(1, 0));
    EXPECT_TRUE(torch::allclose(explicit_dense_q, expected, 1e-5, 1e-6));
}
TEST_F(MtpExecutorTest, testDSparkForceTopK4096SparseDraftQ) {
    const auto* properties = at::cuda::getDeviceProperties(0);
    if (properties->major != 10 || (properties->minor != 0 && properties->minor != 3)) {
        GTEST_SKIP() << "DeepSelect FP32 K4096 requires SM100 or SM103";
    }
    constexpr int64_t        vocab   = 129280;
    auto                     options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto                     markov  = torch::zeros({vocab, 1}, options.dtype(torch::kBFloat16));
    spec::SpeculativeSampler sampler(torch::Tensor(), 1);
    for (int64_t batch : {6, 16}) {
        SCOPED_TRACE(batch);
        auto logits = torch::full({batch, vocab}, -std::numeric_limits<float>::max(), options);
        logits.select(1, vocab - 1).zero_();
        auto anchors     = torch::zeros({batch}, options.dtype(torch::kInt32));
        auto temperature = torch::full({batch}, 0.5f, options);
        auto top_p       = torch::full({batch}, 0.8f, options);
        auto output =
            sampler.sampleDSparkDraft(logits, anchors, temperature, {}, top_p, markov, markov, vocab, false, 4096);
        ASSERT_TRUE(output.all_probs_indices.defined());
        EXPECT_EQ(output.all_probs.size(2), 4096);
        auto q =
            torch::zeros({batch, vocab}, options)
                .scatter_(1, output.all_probs_indices.select(1, 0).to(torch::kLong), output.all_probs.select(1, 0));
        EXPECT_TRUE(q.select(1, vocab - 1).eq(1.0f).all().item<bool>());
        EXPECT_TRUE(q.slice(1, 0, vocab - 1).eq(0.0f).all().item<bool>());
        auto tokens = toVec<int32_t>(output.token_ids.cpu());
        ASSERT_EQ(tokens.size(), batch);
        EXPECT_TRUE(std::all_of(tokens.begin(), tokens.end(), [=](int32_t token) { return token == vocab - 1; }));
    }
}
#endif

TEST_F(MtpExecutorTest, testDecodeOneStepSpecLogitsCapReplacesInvalidDraftWithTargetToken) {
    size_t propose_step = 1;
    size_t vocab_size   = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = vocab_size;
    auto components                 = createMtpExecutorComponents(test_config);

    auto                 stream_new_tokens        = torch::tensor({{2}}, torch::kInt32);
    auto                 stream_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto                 stream_draft_token_probs = torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}});
    StreamSpecUpdateInfo spec_update_info{
        stream_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream_hidden_states, stream_draft_token_probs};

    GenerateStreamPtr stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
    stream->sampling_state_.logits_processors.push_back(
        std::make_shared<RejectDraftTokenSpecProcessor>(3, stream->outputTokenLen()));

    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({2}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({0, 1}, torch::kInt32);
    target_output.logits =
        torch::tensor({0.1f, 0.9f, 0.2f, 0.3f, 0.7f, 0.2f, 0.1f, 0.0f}).reshape({2, 4}).to(torch::kCUDA);
    target_output.all_hidden_states = torch::tensor({0.01f, 0.02f, 0.03f, 0.04f}).reshape({2, 2});

    auto next_draft_input               = GptModelInputs{};
    auto next_draft_output              = GptModelOutputs{};
    next_draft_input.combo_tokens       = torch::tensor({1}, torch::kInt32);
    next_draft_input.input_lengths      = torch::tensor({1}, torch::kInt32);
    next_draft_input.prefix_lengths     = torch::tensor({2}, torch::kInt32);
    next_draft_input.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    next_draft_input.last_hidden_states = target_output.all_hidden_states.narrow(0, 0, 1);
    next_draft_output.logits            = torch::tensor({0.2f, 0.1f, 0.8f, 0.0f}).reshape({1, 4});
    next_draft_output.all_hidden_states = torch::tensor({0.21f, 0.22f}).reshape({1, 2});

    if (components.executor->useStreamAsync()) {
        // Async MTP keeps the full verify width before committing the accepted prefix.
        next_draft_input.combo_tokens       = torch::tensor({1, 2}, torch::kInt32);
        next_draft_input.input_lengths      = torch::tensor({2}, torch::kInt32);
        next_draft_input.last_hidden_states = target_output.all_hidden_states;
        next_draft_output.all_hidden_states =
            torch::tensor({0.21f, 0.22f, 0.0f, 0.0f}).reshape({2, 2}).to(torch::kCUDA);
    }

    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});
    components.fake_draft_model->setInputs({next_draft_input});
    components.fake_draft_model->setOutputs({next_draft_output});

    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4}), torch::tensor({2}, torch::kInt32).reshape({1, 1})};
    if (components.executor->useStreamAsync()) {
        next_draft_sampler_output.token_ids = next_draft_sampler_output.token_ids.to(torch::kCUDA);
        next_draft_sampler_output.all_probs = next_draft_sampler_output.all_probs.to(torch::kCUDA);
    }
    components.fake_fast_topk_sampler->setInputs({next_draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({next_draft_sampler_output});

    auto sampler_input              = SamplerInputs{target_output.logits.clone()};
    sampler_input.logits[0][3]      = BaseLogitsProcessor::neg_inf;
    auto target_sampler_output      = SamplerOutput{torch::tensor({1, 2}, torch::kInt32).reshape({2, 1})};
    target_sampler_output.all_probs = torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}).reshape({2, 4});
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({target_sampler_output});

    auto forced_accept_tokens                    = torch::tensor({{3, 2}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = forced_accept_tokens;
    speculative_sampler_output.accept_tokens     = forced_accept_tokens.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({2}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok());
    stream->waitPendingAsyncBookkeeping();

    checkOutput(stream, {0, 1, 2, 1}, {1, 2}, {0.0, 0.0, 1.0, 0.0}, {});
}

TEST_F(MtpExecutorTest, testDraftPrefillReadsHiddenFromActualCommitModel) {
    auto           components   = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto*          commit_model = components.fake_target_model.get();
    auto*          draft_model  = components.fake_draft_model.get();
    GptModelInputs input;
    input.combo_tokens      = torch::tensor({11, 12}, torch::kInt32);
    input.input_lengths     = torch::tensor({2}, torch::kInt32);
    input.prefix_lengths    = torch::tensor({3}, torch::kInt32);
    input.sequence_lengths  = torch::empty({0}, torch::kInt32);
    input.lm_output_indexes = torch::tensor({1}, torch::kInt32);
    GptModelOutputs output;
    output.all_hidden_states = torch::zeros({2, 2});
    auto commit_hidden       = torch::arange(16, torch::kFloat32).reshape({4, 4});
    commit_model->setInputs({input});
    commit_model->setOutputs({output});
    commit_model->setMtpTargetHiddenStates(commit_hidden);
    draft_model->setMtpTargetHiddenStates(torch::full({4, 4}, -1.0f));
    components.executor->sp_prefill_draft_model_ = std::move(components.fake_target_model);
    components.executor->draft_model_            = std::move(components.fake_draft_model);

    auto resolved_output = components.executor->runDraftPrefillForward(input);
    EXPECT_TRUE(torch::equal(resolved_output.all_hidden_states, commit_hidden.narrow(0, 0, 2)));
    EXPECT_EQ(resolved_output.all_hidden_states.data_ptr(), commit_hidden.data_ptr());
    EXPECT_EQ(commit_model->mtp_hidden_requests, (std::vector<int64_t>{2}));
    EXPECT_EQ(commit_model->forwardCount(), 1);
    EXPECT_TRUE(draft_model->mtp_hidden_requests.empty());
    EXPECT_EQ(draft_model->forwardCount(), 0);
}

TEST_F(MtpExecutorTest, testMultiBatchDecode) {
    runMultiBatchDecode(false);
}

TEST_F(MtpExecutorTest, testMultiBatchDecodeCompactsMtpHiddenBuffer) {
    runMultiBatchDecode(true);
}

void MtpExecutorTest::runMultiBatchDecode(bool use_mtp_hidden_buffer) {
    runMultiBatchDecodeScenario(-1, use_mtp_hidden_buffer);
}

void MtpExecutorTest::runMultiBatchDecodeScenario(int seed_mode, bool use_mtp_hidden_buffer) {
    // test multi batch decode not accept & accept all
    // input s1:[0, 1, 2, 3] + [2] s2:[3, 2, 1] + [3]
    // darft s1:[2]+[1,2,3] s2:[3]+[0,2,2]
    // verify [3, 2, 0, 0, 0], [3, 0, 2, 2, 1]
    // accept [3], [3, 0, 2, 2, 1]
    // next draft [1], [2]
    size_t propose_step = 4;
    size_t vocab_size   = 4;
    size_t batch_size   = 2;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size          = vocab_size;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = vocab_size;
    auto components                 = createMtpExecutorComponents(test_config);

    // Create context stream
    auto stream1_new_tokens        = torch::tensor({{3}}, torch::kInt32);
    auto stream1_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto stream1_draft_token_probs = torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}});

    auto stream2_new_tokens        = torch::tensor({{1}}, torch::kInt32);
    auto stream2_hidden_states     = torch::tensor({{2.1f, 2.12f}});
    auto stream2_draft_token_probs = torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}});

    StreamSpecUpdateInfo spec_update_info1{
        stream1_new_tokens, 1, torch::tensor({2}, torch::kInt32), stream1_hidden_states, stream1_draft_token_probs};
    StreamSpecUpdateInfo spec_update_info2{
        stream2_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream2_hidden_states, stream2_draft_token_probs};

    GenerateStreamPtr stream1 = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2}, spec_update_info1);

    GenerateStreamPtr stream2 = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {3, 2}, spec_update_info2);

    // set fake model outputs
    // set 3 step draft model outputs
    // darft s1:[2]+[1,2,3] s2:[3]+[0,2,2]
    auto draft_input_1  = GptModelInputs{};
    auto draft_input_2  = GptModelInputs{};
    auto draft_input_3  = GptModelInputs{};
    auto draft_output_1 = createRandomGptModelOutputs(2, 4, 2);
    auto draft_output_2 = createRandomGptModelOutputs(2, 4, 2);
    auto draft_output_3 = createRandomGptModelOutputs(2, 4, 2);

    draft_input_1.combo_tokens       = torch::tensor({2, 3}, torch::kInt32);
    draft_input_1.input_lengths      = torch::tensor({3, 2}, torch::kInt32);
    draft_input_1.sequence_lengths   = torch::tensor({3, 2}, torch::kInt32);
    draft_input_1.lm_output_indexes  = torch::tensor({0, 1}, torch::kInt32);
    draft_input_1.last_hidden_states = torch::tensor({0.03f, 0.04f, 2.1f, 2.12f}).reshape({2, 2});

    draft_input_2.combo_tokens       = torch::tensor({1, 0}, torch::kInt32);
    draft_input_2.input_lengths      = torch::tensor({3, 2}, torch::kInt32);
    draft_input_2.sequence_lengths   = torch::tensor({4, 3}, torch::kInt32);
    draft_input_2.lm_output_indexes  = torch::tensor({0, 1}, torch::kInt32);
    draft_input_2.last_hidden_states = draft_output_1.all_hidden_states;

    draft_input_3.combo_tokens       = torch::tensor({2, 2}, torch::kInt32);
    draft_input_3.input_lengths      = torch::tensor({3, 2}, torch::kInt32);
    draft_input_3.sequence_lengths   = torch::tensor({5, 4}, torch::kInt32);
    draft_input_3.lm_output_indexes  = torch::tensor({0, 1}, torch::kInt32);
    draft_input_3.last_hidden_states = draft_output_2.all_hidden_states;

    // accept [3], [3, 0, 2, 2, 1]
    auto next_draft_input  = GptModelInputs{};
    auto next_draft_output = GptModelOutputs{};
    next_draft_output.logits =
        torch::tensor({1.9f, 1.10f, 1.11f, 1.12f, 2.9f, 2.10f, 2.11f, 2.12f}).reshape({(int64_t)batch_size, 4});
    next_draft_output.all_hidden_states =
        torch::tensor({0.1f, 0.11f, 1.1f, 1.11f, 1.2f, 1.22f, 1.3f, 1.33f, 1.4f, 1.44f, 1.5f, 1.55f}).reshape({6, 2});

    next_draft_input.combo_tokens      = torch::tensor({3, 3, 0, 2, 2, 1}, torch::kInt32);
    next_draft_input.input_lengths     = torch::tensor({1, 5}, torch::kInt32);
    next_draft_input.prefix_lengths    = torch::tensor({3, 2}, torch::kInt32);
    next_draft_input.lm_output_indexes = torch::tensor({0, 5}, torch::kInt32);

    // set target model
    // verify [3, 2, 0, 0, 0], [3, 0, 2, 2, 1]
    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({3, 2, 1, 2, 3, 1, 3, 0, 2, 2}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({5, 5}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({3, 2}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, torch::kInt32);

    target_output.logits =
        torch::tensor({0.1f,  0.2f,  0.3f,  0.4f,  1.1f,  1.2f,  1.3f,  1.4f,  2.1f,  2.2f,  2.3f,  2.4f,  3.1f,  3.2f,
                       3.3f,  3.4f,  4.1f,  4.2f,  4.3f,  4.4f,  -0.1f, -0.2f, -0.3f, -0.4f, -1.1f, -1.2f, -1.3f, -1.4f,
                       -2.1f, -2.2f, -2.3f, -2.4f, -3.1f, -3.2f, -3.3f, -3.4f, -4.1f, -4.2f, -4.3f, -4.4f})
            .reshape({(int64_t)(batch_size * (propose_step + 1)), 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f, 0.09f, 0.10f,
                       0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f, 0.17f, 0.18f, 0.19f, 0.20f})
            .reshape({(int64_t)(batch_size * (propose_step + 1)), 2});

    auto target_hidden = target_output.all_hidden_states;
    if (use_mtp_hidden_buffer) {
        /** Extra capacity and distinct values expose both fallback misuse and a post-COMPACT prefix overwrite. */
        auto mtp_hidden_buffer = torch::arange(24, torch::kFloat32).reshape({12, 2}) + 100;
        components.fake_target_model->setMtpTargetHiddenStates(mtp_hidden_buffer);
        target_hidden = mtp_hidden_buffer.narrow(0, 0, 10);
    }
    next_draft_input.last_hidden_states = torch::cat({target_hidden.narrow(0, 0, 1), target_hidden.narrow(0, 5, 5)});

    if (components.executor->useStreamAsync()) {
        // Each stream retains five verify rows, including rejected positions.
        next_draft_input.combo_tokens       = torch::tensor({3, 0, 0, 0, 0, 3, 0, 2, 2, 1}, torch::kInt32);
        next_draft_input.input_lengths      = torch::tensor({5, 5}, torch::kInt32);
        next_draft_input.lm_output_indexes  = torch::tensor({0, 9}, torch::kInt32);
        next_draft_input.last_hidden_states = target_output.all_hidden_states;
        next_draft_output.all_hidden_states =
            torch::tensor({0.1f, 0.11f, 0.0f, 0.0f,  0.0f, 0.0f,  0.0f, 0.0f,  0.0f, 0.0f,
                           1.1f, 1.11f, 1.2f, 1.22f, 1.3f, 1.33f, 1.4f, 1.44f, 1.5f, 1.55f})
                .reshape({10, 2})
                .to(torch::kCUDA);
    }

    auto*      draft_model    = components.fake_draft_model.get();
    FakeModel* seed_model     = nullptr;
    auto       snapshot       = torch::tensor({{11, 12}, {21, 22}}, torch::kInt32).to(torch::kCUDA);
    auto       previous_seeds = torch::tensor({{31, 32}, {41, 42}}, torch::kInt32).to(torch::kCUDA);
    if (seed_mode >= 0) {
        components.executor->mtp_indexer_share_enabled_ = true;
        components.executor->mtp_indexer_topk_          = 2;
        draft_model->indexer_snapshot_                  = snapshot;
        // Request order differs from the previous batch's seed row order.
        auto state1                 = stream1->getMtpAsyncDeviceState();
        state1.mtp_indexer_topk_gpu = previous_seeds.narrow(0, 1, 1);
        stream1->setMtpAsyncDeviceState(state1);
        if (seed_mode == 1) {
            auto state2                 = stream2->getMtpAsyncDeviceState();
            state2.mtp_indexer_topk_gpu = previous_seeds.narrow(0, 0, 1);
            stream2->setMtpAsyncDeviceState(state2);
        }
    }
    if (seed_mode == 0) {
        auto seed  = std::make_unique<FakeModel>();
        seed_model = seed.get();
        seed->setInputs({draft_input_1});
        seed->setOutputs({draft_output_1});
        components.executor->seed_decode_draft_model_ = std::move(seed);
        draft_model->setInputs({draft_input_2, draft_input_3, next_draft_input});
        draft_model->setOutputs({draft_output_2, draft_output_3, next_draft_output});
    } else {
        draft_model->setInputs({draft_input_1, draft_input_2, draft_input_3, next_draft_input});
        draft_model->setOutputs({draft_output_1, draft_output_2, draft_output_3, next_draft_output});
    }

    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    // set draft sampler outputs
    // darft s1:[2]+[1,2,3] s2:[3]+[0,2,2]
    // next draft [1], [2]
    auto draft_sampler_output_1    = spec::FastTopKSamplerOutput{};
    auto draft_sampler_output_2    = spec::FastTopKSamplerOutput{};
    auto draft_sampler_output_3    = spec::FastTopKSamplerOutput{};
    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{};

    draft_sampler_output_1.token_ids = torch::tensor({1, 0}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_1.all_probs =
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}).reshape({(int64_t)batch_size, 4});
    draft_sampler_output_2.token_ids = torch::tensor({2, 2}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_2.all_probs =
        torch::tensor({0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}).reshape({(int64_t)batch_size, 4});
    draft_sampler_output_3.token_ids = torch::tensor({3, 2}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_3.all_probs =
        torch::tensor({1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}).reshape({(int64_t)batch_size, 4});
    next_draft_sampler_output.token_ids = torch::tensor({1, 2}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    next_draft_sampler_output.all_probs =
        torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}).reshape({(int64_t)batch_size, 4});

    if (components.executor->useStreamAsync()) {
        next_draft_sampler_output.token_ids = next_draft_sampler_output.token_ids.to(torch::kCUDA);
        next_draft_sampler_output.all_probs = next_draft_sampler_output.all_probs.to(torch::kCUDA);
    }

    components.fake_fast_topk_sampler->setInputs(
        {draft_output_1.logits, draft_output_2.logits, draft_output_3.logits, next_draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs(
        {draft_sampler_output_1, draft_sampler_output_2, draft_sampler_output_3, next_draft_sampler_output});

    // set fake sampler outputs
    auto target_sample_all_probs_data = createRandomVector<float>(batch_size * (propose_step + 1) * vocab_size, 1);
    auto sampler_input                = SamplerInputs{target_output.logits};
    auto sampler_output =
        SamplerOutput{torch::tensor({3, 2, 0, 0, 0, 3, 0, 2, 2, 1}, torch::kInt32).reshape({(int64_t)batch_size, 5})};
    sampler_output.all_probs = torch::tensor(target_sample_all_probs_data)
                                   .reshape({(int64_t)(batch_size * (propose_step + 1)), (int64_t)vocab_size});
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    // set fake speculative sampler outputs
    auto accept_tokens                           = torch::tensor({{3, 0, 0, 0, 0}, {3, 0, 2, 2, 1}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = accept_tokens;
    speculative_sampler_output.accept_tokens     = accept_tokens.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({1, 5}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    auto draft_spec_sample_input                 = SamplerOutput{};
    auto target_spec_sample_input                = SamplerOutput{};

    vector<vector<float>> draft_all_probs_list;
    draft_all_probs_list.push_back({0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0});
    draft_all_probs_list.push_back(toVec<float>(draft_output_1.logits));
    draft_all_probs_list.push_back(toVec<float>(draft_output_2.logits));
    draft_all_probs_list.push_back(toVec<float>(draft_output_3.logits));
    draft_spec_sample_input.token_ids = torch::tensor({2, 1, 2, 3, 3, 0, 2, 2}, torch::kInt32).reshape({2, 4});
    draft_spec_sample_input.all_probs = torch::tensor(catVectors(draft_all_probs_list)).reshape({4, 8});
    target_spec_sample_input.all_probs =
        torch::tensor(target_sample_all_probs_data)
            .reshape({(int64_t)batch_size, (int64_t)(propose_step + 1), (int64_t)vocab_size});

    components.fake_speculative_sampler->setInputs({draft_spec_sample_input, target_spec_sample_input});
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    auto* target_model = components.fake_target_model.get();

    // Replace models with fake models
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    // Verify executor was created successfully
    auto status = components.executor->process(ScheduleOutput{{stream1, stream2}});
    ASSERT_TRUE(status.ok());
    stream1->waitPendingAsyncBookkeeping();
    stream2->waitPendingAsyncBookkeeping();
    if (seed_mode >= 0) {
        if (seed_mode == 1) {
            EXPECT_TRUE(torch::equal(draft_model->loaded_indexer_seed_, previous_seeds.flip({0})));
            EXPECT_EQ(draft_model->forwardCount(), 4);
        } else {
            EXPECT_FALSE(draft_model->loaded_indexer_seed_.defined());
            EXPECT_EQ(seed_model->forwardCount(), 1);
            EXPECT_EQ(draft_model->forwardCount(), 3);
        }
        snapshot.zero_();
        EXPECT_EQ(toVec<int>(stream1->getMtpAsyncDeviceState().mtp_indexer_topk_gpu.cpu()), (vector<int>{11, 12}));
        EXPECT_EQ(toVec<int>(stream2->getMtpAsyncDeviceState().mtp_indexer_topk_gpu.cpu()), (vector<int>{21, 22}));
    }

    // check stream result
    checkOutput(stream1, {0, 1, 2, 3, 3}, {3, 1}, {0, 1, 0, 0}, {0.1, 0.11});
    checkOutput(stream2, {3, 2, 1, 3, 0, 2, 2, 1}, {1, 2}, {0.0, 1.0, 0.0, 0.0}, {1.5, 1.55});
    EXPECT_EQ(target_model->mtp_hidden_requests, (std::vector<int64_t>{10}));
}

TEST_F(MtpExecutorTest, testIndexerSeedsFollowRequestOrderAndSnapshotIsIsolated) {
    runMultiBatchDecodeScenario(1);
}

TEST_F(MtpExecutorTest, testMissingIndexerSeedUsesSeedGraphOnlyForFirstProposal) {
    runMultiBatchDecodeScenario(0);
}

class MtpExecutorPositionTest: public MtpExecutorTest, public ::testing::WithParamInterface<std::tuple<bool, bool>> {};

TEST_P(MtpExecutorPositionTest, DraftModelDecodeExpandsTargetVerifyPositionIds) {
    const auto [prepare_geometry, captured_loop] = GetParam();
    size_t propose_step = 4;
    size_t batch_size   = 2;
    size_t vocab_size   = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle      = propose_step;
    test_config.vocab_size_override    = vocab_size;
    test_config.mm_position_ids_style  = MROPE;
    test_config.position_id_len_factor = 3;
    auto components                    = createMtpExecutorComponents(test_config);

    auto stream_model_config                                  = components.model_config;
    stream_model_config.mm_model_config.mm_position_ids_style = MROPE;
    stream_model_config.attn_config.rope_config.index_factor  = 3;
    auto stream1                                              = createContextStream(
        stream_model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3, 0, 1});
    auto stream2 = createContextStream(
        stream_model_config, components.runtime_config, components.resource_context, {1, 2, 3, 0, 1, 2, 3, 0});
    stream1->setContextPositionIds(torch::tensor({0, 0, 0}, torch::kInt32));
    stream2->setContextPositionIds(torch::tensor({0, 0, 0}, torch::kInt32));

    auto sp_output_buffer1    = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer1->tokens = torch::tensor({10, 11}, torch::kInt32).reshape({1, 2});
    stream1->setSPOutputBuffer(sp_output_buffer1);

    auto sp_output_buffer2    = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer2->tokens = torch::tensor({20, 21}, torch::kInt32).reshape({1, 2});
    stream2->setSPOutputBuffer(sp_output_buffer2);

    StreamGroups stream_groups({stream1, stream2});

    GptModelInputs model_input;
    model_input.combo_tokens       = torch::tensor({11, 21}, torch::kInt32);
    model_input.input_lengths      = torch::tensor({5, 6}, torch::kInt32);
    model_input.sequence_lengths   = torch::tensor({5, 7}, torch::kInt32);
    model_input.lm_output_indexes  = torch::tensor({0, 1}, torch::kInt32);
    model_input.last_hidden_states = torch::tensor({0.1f, 0.2f, 1.1f, 1.2f}, torch::kFloat32).reshape({2, 2});
    model_input.combo_position_ids = torch::tensor({5, 5, 5, 7, 7, 7}, torch::kInt32);

    auto makeDraftInput = [](std::vector<int> combo_tokens,
                             std::vector<int> sequence_lengths,
                             torch::Tensor    last_hidden_states,
                             std::vector<int> combo_position_ids = {}) {
        GptModelInputs input;
        input.combo_tokens       = torch::tensor(combo_tokens, torch::kInt32);
        input.input_lengths      = torch::tensor({5, 6}, torch::kInt32);
        input.sequence_lengths   = torch::tensor(sequence_lengths, torch::kInt32);
        input.lm_output_indexes  = torch::tensor({0, 1}, torch::kInt32);
        input.last_hidden_states = std::move(last_hidden_states);
        if (!combo_position_ids.empty()) {
            input.combo_position_ids = torch::tensor(combo_position_ids, torch::kInt32);
        }
        return input;
    };

    auto draft_output_1 = createRandomGptModelOutputs(batch_size, vocab_size, 2);
    auto draft_output_2 = createRandomGptModelOutputs(batch_size, vocab_size, 2);
    auto draft_output_3 = createRandomGptModelOutputs(batch_size, vocab_size, 2);

    components.fake_draft_model->setInputs({
        makeDraftInput({11, 21}, {5, 7}, model_input.last_hidden_states, {5, 5, 5, 7, 7, 7}),
        makeDraftInput({12, 22}, {6, 8}, draft_output_1.all_hidden_states, {6, 6, 6, 8, 8, 8}),
        makeDraftInput({13, 23}, {7, 9}, draft_output_2.all_hidden_states, {7, 7, 7, 9, 9, 9}),
    });
    if (captured_loop) {
        GptModelOutputs proposal;
        proposal.draft_token_ids = torch::tensor({12, 13, 14, 22, 23, 24}, torch::kInt32).reshape({2, 3}).cuda();
        components.fake_draft_model->setOutputs({proposal});
    } else {
        components.fake_draft_model->setOutputs({draft_output_1, draft_output_2, draft_output_3});
    }
    auto* active_draft_model   = components.fake_draft_model.get();
    auto* active_draft_sampler = components.fake_fast_topk_sampler.get();

    spec::FastTopKSamplerOutput draft_sampler_output_1;
    draft_sampler_output_1.token_ids = torch::tensor({12, 22}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_1.all_probs = torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}, torch::kFloat32)
                                           .reshape({(int64_t)batch_size, (int64_t)vocab_size});

    spec::FastTopKSamplerOutput draft_sampler_output_2;
    draft_sampler_output_2.token_ids = torch::tensor({13, 23}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_2.all_probs = torch::tensor({0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}, torch::kFloat32)
                                           .reshape({(int64_t)batch_size, (int64_t)vocab_size});

    spec::FastTopKSamplerOutput draft_sampler_output_3;
    draft_sampler_output_3.token_ids = torch::tensor({14, 24}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_3.all_probs = torch::tensor({0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f}, torch::kFloat32)
                                           .reshape({(int64_t)batch_size, (int64_t)vocab_size});

    components.fake_fast_topk_sampler->setInputs({draft_output_1.logits, draft_output_2.logits, draft_output_3.logits});
    components.fake_fast_topk_sampler->setOutputs(
        {draft_sampler_output_1, draft_sampler_output_2, draft_sampler_output_3});

    components.executor->setDraftModel(std::move(components.fake_draft_model));
    components.executor->setFastTopKSampler(std::move(components.fake_fast_topk_sampler));

    auto*                         target_model = components.fake_target_model.get();
    std::optional<GptModelInputs> geometry;
    if (prepare_geometry) {
        target_model->enableSpeculativeTargetCommit();
        components.executor->setTargetModel(std::move(components.fake_target_model));
        components.executor->target_commit_runner_.emplace(cuda_graph::graphGetStreamFromPool(false));
        geometry = components.executor->launchTargetVerifyPrepareAsync(model_input, batch_size);
        ASSERT_TRUE(geometry.has_value());
    }
    torch::Tensor              draft_token_ids_t;
    int64_t                    model_forward_us = 0;
    components.executor->draftModelDecode(
        model_input, stream_groups, draft_token_ids_t, model_forward_us, geometry ? &*geometry : nullptr);
    EXPECT_EQ(active_draft_model->forwardCount(), captured_loop ? 1u : propose_step - 1);
    EXPECT_EQ(active_draft_sampler->forwardCount(), captured_loop ? 0u : propose_step - 1);
    if (geometry) {
        components.executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
        EXPECT_EQ(model_input.input_lengths.data_ptr(), geometry->input_lengths.data_ptr());
        EXPECT_EQ(model_input.lm_output_indexes.data_ptr(), geometry->lm_output_indexes.data_ptr());
        EXPECT_EQ(model_input.combo_position_ids.data_ptr(), geometry->combo_position_ids.data_ptr());
    }

    EXPECT_EQ((std::vector<int>{10, 11, 12, 13, 14, 20, 21, 22, 23, 24}), toVec<int>(model_input.combo_tokens));
    EXPECT_EQ((std::vector<int>{5, 5}), toVec<int>(model_input.input_lengths));
    // Without an explicit prefix, target verification resumes at the same
    // cache position as the first shifted draft write.
    EXPECT_EQ((std::vector<int>{5, 7}), toVec<int>(model_input.prefix_lengths));
    EXPECT_EQ(0, model_input.sequence_lengths.numel());
    EXPECT_EQ((std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}), toVec<int>(model_input.lm_output_indexes));

    EXPECT_EQ((std::vector<int>{5, 5, 5, 6, 6, 6, 7, 7, 7, 8,  8,  8,  9,  9,  9,
                                7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11}),
              toVec<int>(model_input.combo_position_ids));

    // Multimodal decode retains a B-row mask; target verification consumes
    // B * (gamma + 1) generated text rows and must not reuse that mask.
    model_input.text_tokens_mask = torch::ones({(int64_t)batch_size}, torch::kInt32);
    target_model->setInputs({model_input});
    target_model->setOutputs({createRandomGptModelOutputs(batch_size * (propose_step + 1), vocab_size, 2)});
    target_model->forward_hook = [](GptModelInputs& inputs) {
        EXPECT_TRUE(inputs.is_target_verify);
        EXPECT_FALSE(inputs.text_tokens_mask.defined());
    };
    if (!prepare_geometry) {
        components.executor->setTargetModel(std::move(components.fake_target_model));
    }
    components.executor->runTargetVerifyForward(model_input, stream_groups);
}

INSTANTIATE_TEST_SUITE_P(ImmutableGeometry,
                         MtpExecutorPositionTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()));

TEST_F(MtpExecutorTest, testDSparkDraftMasksInvalidTemperatureAndUsesProbabilitySampling) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 6;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto stochastic_stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto config         = stochastic_stream->generateConfig();
    config->do_sample   = true;
    config->top_k       = 0;
    config->temperature = std::numeric_limits<float>::quiet_NaN();
    StreamGroups stream_groups({stochastic_stream});

    auto base_logits = torch::tensor({6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f}, torch::kFloat32).repeat({gamma, 1});
    base_logits      = base_logits.to(torch::kCUDA);
    auto anchors     = torch::tensor({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto output = components.executor->sampleDSparkDraft(stream_groups, base_logits, anchors);

    EXPECT_FLOAT_EQ(config->temperature, 1.0f);
    ASSERT_FALSE(output.token_ids_are_point_mass);
    ASSERT_EQ((std::vector<int64_t>{1, gamma, vocab_size}), output.all_probs.sizes().vec());
    EXPECT_TRUE(output.token_ids.ge(0).all().item<bool>());
    EXPECT_TRUE(output.token_ids.lt(vocab_size).all().item<bool>());
    auto expected_q = torch::softmax(base_logits.reshape({1, gamma, vocab_size}), -1);
    EXPECT_TRUE(torch::allclose(output.all_probs, expected_q));

    config->temperature  = -1.0f;
    auto negative_output = components.executor->sampleDSparkDraft(stream_groups, base_logits, anchors);
    EXPECT_FLOAT_EQ(config->temperature, 1.0f);
    EXPECT_TRUE(torch::allclose(negative_output.all_probs, expected_q));
}

TEST_F(MtpExecutorTest, testDSparkFakeDecodeStartsWithoutProposalState) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 16;

    ModelConfig     model_config;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;
    model_config.max_seq_len = 64;
    model_config.vocab_size  = vocab_size;
    model_config.hidden_size = 8;
    model_config.data_type   = TYPE_FP16;

    auto stream =
        MtpExecutor::createMinFakeDecodeStream(gamma, model_config, runtime_config, resource_context, vocab_size, true);
    auto sp_buffer = stream->getSPOutputBuffer();
    ASSERT_NE(sp_buffer, nullptr);
    EXPECT_EQ((std::vector<int64_t>{1, 1}), sp_buffer->tokens.sizes().vec());
    EXPECT_FALSE(sp_buffer->all_probs.defined());
    EXPECT_FALSE(sp_buffer->hidden_states.defined());
    EXPECT_FALSE(stream->getProposeTokensGpu().defined());

    StreamSpecUpdateInfo update_info{
        torch::tensor({7}, torch::kInt32).reshape({1, 1}), 1, torch::Tensor(), torch::Tensor(), torch::Tensor()};
    update_info.speculative_propose_step = 3;
    update_info.accepted_draft_tokens    = 2;
    stream->specUpdate(update_info);

    EXPECT_EQ((std::vector<int32_t>{7}), toVec<int32_t>(sp_buffer->tokens));
    EXPECT_TRUE(stream->getProposeToken().empty());
    EXPECT_EQ(stream->spIterCount(), 1);
    EXPECT_EQ((std::vector<int32_t>{1, 1, 0}), stream->speculativeAcceptedTokensPerPos());
}

TEST_F(MtpExecutorTest, testFakeDecodeUsesHyperConnectionInputHiddenSize) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 16;

    ModelConfig     model_config;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;
    model_config.max_seq_len = 64;
    model_config.vocab_size  = vocab_size;
    model_config.hidden_size = 8;
    model_config.hc_mult     = 4;
    model_config.data_type   = TYPE_FP16;

    auto stream = MtpExecutor::createMinFakeDecodeStream(
        gamma, model_config, runtime_config, resource_context, vocab_size, false);
    auto sp_buffer = stream->getSPOutputBuffer();
    ASSERT_NE(sp_buffer, nullptr);
    ASSERT_TRUE(sp_buffer->hidden_states.defined());
    EXPECT_EQ((std::vector<int64_t>{1, 32}), sp_buffer->hidden_states.sizes().vec());
}

TEST_F(MtpExecutorTest, MixedPreviousTargetTokensUseDeviceStateWithoutBookkeepingWait) {
    auto components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto steady =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto fresh =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {1, 2});
    auto stale    = std::make_shared<SpeculativeExecutorStreamOutput>();
    stale->tokens = torch::tensor({-999}, torch::kInt32);
    steady->setSPOutputBuffer(stale);
    auto initial    = std::make_shared<SpeculativeExecutorStreamOutput>();
    initial->tokens = torch::tensor({20}, torch::kInt32);
    fresh->setSPOutputBuffer(initial);
    GenerateStream::MtpAsyncDeviceState state;
    state.accept_tokens_gpu = torch::tensor({10, 11, 12}, torch::kInt32).cuda();
    state.accept_len_gpu    = torch::tensor({2}, torch::kInt32).cuda();
    steady->setMtpAsyncDeviceState(state);
    steady->incPendingAsyncBookkeeping();
    bool          from_device = false;
    torch::Tensor result;
    try {
        result = components.executor->gatherPreviousTargetTokens(StreamGroups({steady, fresh}), 2, true, from_device);
    } catch (...) {
        steady->decPendingAsyncBookkeepingAndMaybeRelease();
        throw;
    }
    // No worker will finish until the call above returns, so an inserted join
    // would deadlock. The poisoned host row must never reach the output.
    EXPECT_TRUE(steady->hasPendingAsyncBookkeeping());
    steady->decPendingAsyncBookkeepingAndMaybeRelease();
    EXPECT_TRUE(from_device);
    EXPECT_EQ((std::vector<int>{11, 20}), toVec<int>(result));
    initial->tokens.fill_(21);
    result = components.executor->gatherPreviousTargetTokens(StreamGroups({fresh}), 1, true, from_device);
    EXPECT_FALSE(from_device);
    EXPECT_EQ((std::vector<int>{21}), toVec<int>(result));
}

TEST_F(MtpExecutorTest, HostTargetStatusDoesNotAllocateDeviceStatusAndPropagatesFailure) {
    auto  components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto* model      = components.fake_target_model.get();
    model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    components.executor->parallelism_config_.tp_size = 2;
    std::vector<bool> seen;
    model->host_status_reducer = [&seen](bool ok) -> std::optional<bool> {
        seen.push_back(ok);
        return false;
    };
    EXPECT_FALSE(components.executor->reduceSpeculativeTargetPrepareStatus(true));
    EXPECT_FALSE(components.executor->reduceSpeculativeTargetPrepareStatus(false));
    EXPECT_EQ(seen, (std::vector<bool>{true, false}));
    model->host_status_reducer = [](bool ok) -> std::optional<bool> { return ok; };
    EXPECT_TRUE(components.executor->reduceSpeculativeTargetPrepareStatus(true));
    model->host_status_reducer = [](bool) -> std::optional<bool> { throw std::runtime_error("poisoned host status"); };
    EXPECT_THROW(components.executor->reduceSpeculativeTargetPrepareStatus(true), std::runtime_error);
    model->host_status_reducer = {};
    EXPECT_THROW(components.executor->reduceSpeculativeTargetPrepareStatus(true), std::runtime_error);
    // TP1 remains local and never enters the transport, even when configured.
    components.executor->parallelism_config_.tp_size = 1;
    EXPECT_TRUE(components.executor->reduceSpeculativeTargetPrepareStatus(true));
    EXPECT_FALSE(components.executor->reduceSpeculativeTargetPrepareStatus(false));
}

TEST_F(MtpExecutorTest, testSpeculativeTargetCommitDefaultIsNoop) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    auto accept_len = torch::tensor({2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1);
    EXPECT_TRUE(status.ok());
    EXPECT_FALSE(target_model->preparedAcceptLen().defined());
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 0u);
}

TEST_F(MtpExecutorTest, testLocalSamplingFailureRendezvousAbortsWithoutCommit) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        return local_ok;
    };

    auto status = components.executor->rendezvousSpeculativeTargetSamplingStatus(
        absl::InternalError("injected local sampling failure"));
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
    EXPECT_EQ(std::string(status.message()), "speculative target sampling/cap failed on at least one TP rank");
    EXPECT_EQ(reduction_count, 2u);  // sampling readiness, then rollback consensus
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
}

TEST_F(MtpExecutorTest, testRemoteSpecLogitsLaunchFailureRendezvousAbortsBeforeTargetForward) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        if (reduction_count == 1) {
            EXPECT_TRUE(local_ok);
            return false;  // Simulate rank 0 failing event/check/async launch.
        }
        return local_ok;
    };

    auto status = components.executor->rendezvousSpeculativeTargetPhaseStatus(absl::OkStatus(), "spec-logits launch");
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
    EXPECT_EQ(std::string(status.message()), "speculative target spec-logits launch failed on at least one TP rank");
    EXPECT_EQ(reduction_count, 2u);  // launch readiness, then rollback consensus
    EXPECT_EQ(target_model->forwardCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
}

TEST_F(MtpExecutorTest, testRemoteSamplingFailureRendezvousAbortsWithoutCommit) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        if (reduction_count == 1) {
            EXPECT_TRUE(local_ok);
            return false;  // Simulate another TP rank failing sampling.
        }
        return local_ok;
    };

    auto status = components.executor->rendezvousSpeculativeTargetSamplingStatus(absl::OkStatus());
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
    EXPECT_EQ(std::string(status.message()), "speculative target sampling/cap failed on at least one TP rank");
    EXPECT_EQ(reduction_count, 2u);  // sampling readiness, then rollback consensus
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
}

TEST_F(MtpExecutorTest, testSamplingFailureWithoutHooksPreservesLocalStatus) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        return local_ok;
    };
    const auto local_status = absl::InvalidArgumentError("legacy no-hook sampling failure");

    auto status = components.executor->rendezvousSpeculativeTargetSamplingStatus(local_status);
    EXPECT_EQ(status, local_status);
    EXPECT_EQ(reduction_count, 0u);
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 0u);
}

TEST_F(MtpExecutorTest, testSpeculativeTargetPrepareFailureAbortsBeforeCommit) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit("injected prepare failure");
    components.executor->setTargetModel(std::move(components.fake_target_model));
    auto accept_len = torch::tensor({2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find("injected prepare failure"), std::string::npos);
    EXPECT_EQ(toVec<int32_t>(target_model->preparedAcceptLen()), (std::vector<int32_t>{2}));
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
}

TEST_F(MtpExecutorTest, testSpeculativeTargetPrepareExceptionBecomesStatusAndAborts) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    target_model->setSpeculativeTargetPrepareThrows(true);
    components.executor->setTargetModel(std::move(components.fake_target_model));
    auto accept_len = torch::tensor({2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find("injected prepare exception"), std::string::npos);
    EXPECT_EQ(toVec<int32_t>(target_model->preparedAcceptLen()), (std::vector<int32_t>{2}));
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
}

TEST_F(MtpExecutorTest, testSpeculativeTargetInvalidAcceptLenRendezvousBeforeReturn) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        return local_ok;
    };
    auto invalid_accept_len = torch::tensor({2}, torch::kInt32);

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(invalid_accept_len, 1);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find("accept_len validation failed"), std::string::npos);
    EXPECT_EQ(reduction_count, 2u);  // readiness failure, then rollback consensus
    EXPECT_FALSE(target_model->preparedAcceptLen().defined());
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
}

TEST_F(MtpExecutorTest, testSpeculativeTargetCommitExceptionRollsBack) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    target_model->setSpeculativeTargetCommitThrows(true);
    components.executor->setTargetModel(std::move(components.fake_target_model));
    auto accept_len = torch::tensor({2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find("injected commit exception"), std::string::npos);
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
    EXPECT_FALSE(target_model->speculativeTargetStateCommitted());
    EXPECT_FALSE(target_model->speculativeTargetUndoRetained());
}

TEST_F(MtpExecutorTest, PreparedVerifyGeometryPreservesDevicePositionAxes) {
    auto components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    components.fake_target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    components.executor->target_commit_runner_.emplace(cuda_graph::graphGetStreamFromPool(false));
    const auto     i32 = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
    GptModelInputs input;
    input.combo_tokens     = torch::tensor({10, 20}, i32);
    input.input_lengths    = torch::ones({2}, i32);
    input.sequence_lengths = torch::tensor({63, 127}, i32);
    input.prefix_lengths   = input.sequence_lengths;
    // Different per-axis offsets must survive without consulting host streams.
    input.combo_position_ids = torch::tensor({63, 69, 101, 127, 203, 511}, i32);
    auto geometry            = components.executor->launchTargetVerifyPrepareAsync(input, 2);
    ASSERT_TRUE(geometry.has_value());
    components.executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    const int64_t    width = components.executor->propose_step_ + 1;
    std::vector<int> expected;
    for (const auto& tuple : {std::vector<int>{63, 69, 101}, std::vector<int>{127, 203, 511}}) {
        for (int64_t step = 0; step < width; ++step) {
            for (int value : tuple) {
                expected.push_back(value + step);
            }
        }
    }
    EXPECT_EQ(expected, toVec<int>(geometry->combo_position_ids));
    EXPECT_EQ((std::vector<int>{63, 69, 101, 127, 203, 511}), toVec<int>(input.combo_position_ids));
    EXPECT_EQ((std::vector<int>{63, 127}), toVec<int>(geometry->prefix_lengths));
    EXPECT_EQ((std::vector<int>{64, 128}), toVec<int>(geometry->sequence_lengths_plus_1));
    EXPECT_EQ(2 * width, geometry->lm_output_indexes.numel());
    EXPECT_TRUE(torch::equal(geometry->lm_output_indexes, torch::arange(2 * width, i32)));
}

TEST_F(MtpExecutorTest, DeviceHandoffPreparesDenseExtendBeforeRejectionOnlyOnce) {
    auto  components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto* executor   = components.executor.get();
    auto* draft      = components.fake_draft_prefill_model.get();
    components.fake_target_model->enableSpeculativeTargetCommit();
    executor->setTargetModel(std::move(components.fake_target_model));
    executor->setDraftPrefillModel(std::move(components.fake_draft_prefill_model));
    executor->target_commit_runner_.emplace(cuda_graph::graphGetStreamFromPool(false));
    executor->batch_stream_processor_->device_handoff_ = true;
    EXPECT_TRUE(executor->useStreamAsync());
    EXPECT_TRUE(executor->useDeviceInput());
    EXPECT_TRUE(executor->useDropBroadSync());

    const auto     i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GptModelInputs input;
    input.combo_tokens       = torch::zeros({8}, i32);
    input.input_lengths      = torch::full({2}, 4, i32);
    input.prefix_lengths     = torch::tensor({63, 127}, i32);
    input.sequence_lengths   = torch::empty({0}, i32);
    input.combo_position_ids = torch::tensor({63, 64, 65, 66, 127, 128, 129, 130}, i32);
    input.is_target_verify   = true;
    GptModelInputs prepared;
    draft->setInputObserver([&](const GptModelInputs& inputs) { prepared = inputs; });
    executor->launchDraftPrefillPrepareAsync(input);
    // Acceptance changes values and output rows, never attention geometry.
    input.combo_tokens      = torch::ones({8}, i32);
    input.lm_output_indexes = torch::tensor({0, 7}, i32);
    executor->launchDraftPrefillPrepareAsync(input, /*post_rejection=*/true);
    executor->draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(draft->prepareAttentionCount(), 1u);
    EXPECT_FALSE(prepared.is_target_verify);
    EXPECT_TRUE(torch::equal(prepared.input_lengths, input.input_lengths));
    EXPECT_TRUE(torch::equal(prepared.prefix_lengths, input.prefix_lengths));
    EXPECT_TRUE(torch::equal(prepared.combo_position_ids, input.combo_position_ids));
    EXPECT_EQ(prepared.combo_tokens.sum().item<int>(), 0);
}

TEST_F(MtpExecutorTest, DeviceHandoffUploadsInitialPositionsBeforePublishingNextRound) {
    auto  components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto* executor   = components.executor.get();
    executor->target_commit_runner_.emplace(cuda_graph::graphGetStreamFromPool(false));
    GptModelInputs input;
    input.combo_position_ids = torch::tensor({5, 8, 11, 6, 9, 12, 7, 10, 13, 8, 11, 14},
                                             torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    executor->ensureModelInputsOnCuda(input, "test.first_decode");
    ASSERT_TRUE(input.combo_position_ids.is_cuda());
    const auto accept = torch::full({1}, 2, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto       next   = MtpExecutor::advanceVerifyPositionIds(input.combo_position_ids, accept, 1, 4);
    EXPECT_TRUE(torch::equal(next.cpu().reshape({-1}), torch::tensor({7, 10, 13}, torch::kInt32)));
}

TEST_F(MtpExecutorTest, DeferredTargetCommitPropagatesFailureAfterRollingBack) {
    auto  components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto* target     = components.fake_target_model.get();
    target->enableSpeculativeTargetCommit();
    target->setSpeculativeTargetCommitThrows(true);
    components.executor->setTargetModel(std::move(components.fake_target_model));

    const auto main_stream = cuda_graph::graphGetCurrentStream();
    components.executor->target_commit_runner_.emplace(cuda_graph::graphGetStreamFromPool(false));
    auto accept_len = torch::full({1}, 2, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    std::shared_future<absl::Status> completion;
    ASSERT_TRUE(components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1, false, &completion).ok());
    ASSERT_TRUE(completion.valid());

    components.executor->target_commit_runner_->sync(main_stream);

    components.executor->pending_target_commit_ = completion;
    EXPECT_FALSE(components.executor->waitPendingTargetCommit().ok());
    EXPECT_FALSE(components.executor->pending_target_commit_.valid());
    EXPECT_FALSE(completion.get().ok());
    EXPECT_NE(completion.get().ToString().find("injected commit exception"), std::string::npos);
    EXPECT_EQ(target->speculativeTargetAbortCount(), 1u);
    EXPECT_FALSE(target->speculativeTargetStateCommitted());
    EXPECT_FALSE(target->speculativeTargetUndoRetained());
}

TEST_F(MtpExecutorTest, AsyncTargetVerdictSeparatesEnqueueFromVerdictAndPropagatesFailure) {
    for (bool verdict_ok : {true, false}) {
        auto  components = createMtpExecutorComponents(MtpExecutorTestConfig{});
        auto* target     = components.fake_target_model.get();
        target->enableSpeculativeTargetCommit();
        std::promise<void> release_verdict;
        auto               verdict_gate = release_verdict.get_future().share();
        target->enableAsyncSpeculativeTargetVerdict([verdict_gate, verdict_ok]() -> std::string {
            verdict_gate.wait();
            return verdict_ok ? std::string{} : std::string("injected async verdict failure");
        });
        components.executor->setTargetModel(std::move(components.fake_target_model));
        components.executor->target_verdict_runner_.emplace(cuda_graph::graphGetStreamFromPool(false));
        components.executor->target_commit_runner_.emplace(cuda_graph::graphGetStreamFromPool(false));

        auto accept_len = torch::full({1}, 2, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        std::shared_future<absl::Status> pending_commit;
        std::shared_future<absl::Status> pending_verdict;
        ASSERT_TRUE(components.executor
                        ->prepareAndCommitSpeculativeTargetState(accept_len, 1, false, &pending_commit, &pending_verdict)
                        .ok());
        ASSERT_TRUE(pending_commit.valid());
        ASSERT_TRUE(pending_verdict.valid());

        // Enqueue future completes immediately while the verdict worker is still
        // blocked on verdict_gate, proving Target Verify launch is unblocked.
        ASSERT_EQ(pending_commit.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_TRUE(pending_commit.get().ok());
        EXPECT_TRUE(target->lastPrepareDeferVerdict());
        EXPECT_EQ(pending_verdict.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);

        components.executor->pending_target_commit_  = pending_commit;
        components.executor->pending_target_verdict_ = pending_verdict;
        EXPECT_TRUE(components.executor->waitPendingTargetCommit().ok());
        EXPECT_FALSE(components.executor->pending_target_commit_.valid());
        EXPECT_TRUE(components.executor->pending_target_verdict_.valid());

        release_verdict.set_value();
        auto verdict_status = components.executor->waitPendingTargetVerdict();
        EXPECT_FALSE(components.executor->pending_target_verdict_.valid());
        EXPECT_EQ(verdict_status.ok(), verdict_ok);
        if (!verdict_ok) {
            EXPECT_NE(verdict_status.ToString().find("injected async verdict failure"), std::string::npos);
        }
        EXPECT_EQ(target->speculativeTargetVerdictCount(), 1u);
    }
}

TEST_F(MtpExecutorTest, OutputPublicationWaitsForTargetCommitVerdict) {
    for (bool commit_ok : {false, true}) {
        MtpExecutorTestConfig config;
        config.gen_num_per_cycle = 3;
        auto components          = createMtpExecutorComponents(config);
        auto stream              = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1}, 8);
        auto output    = std::make_shared<SpeculativeExecutorStreamOutput>();
        output->tokens = torch::full({1, 2}, -1, torch::kInt32);
        stream->setSPOutputBuffer(output);
        StreamGroups groups({stream});
        components.executor->batch_stream_processor_->device_handoff_ = true;
        speculative::SpeculativeSamplerOutput accepted;
        accepted.accept_len_cpu    = torch::tensor({1}, torch::kInt32);
        accepted.accept_tokens_cpu = torch::tensor({{2, 0, 0, 0}}, torch::kInt32);
        accepted.accept_len        = accepted.accept_len_cpu.cuda();
        accepted.accept_tokens     = accepted.accept_tokens_cpu.cuda();
        MergedOutput draft;
        draft.sampler_output.token_ids = torch::tensor({{3}}, torch::kInt32).cuda();
        draft.model_output.all_hidden_states =
            torch::zeros({4, 2}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
        GenerateStream::MtpAsyncDeviceState next;
        next.last_hidden_states_gpu = draft.model_output.all_hidden_states.narrow(0, 0, 1);
        next.accept_len_gpu         = accepted.accept_len;
        next.accept_tokens_gpu      = accepted.accept_tokens;
        next.propose_tokens_gpu     = draft.sampler_output.token_ids;
        auto ready                  = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        ready->record(cuda_graph::graphGetCurrentStream());
        // Destroy the promise before the executor on a failed assertion so a
        // broken-promise exception wakes the worker instead of hanging cleanup.
        std::promise<absl::Status> verdict;
        auto                       completion = verdict.get_future().share();
        ASSERT_TRUE(
            components.executor
                ->dispatchDecodeAsync(
                    groups, accepted, draft, std::nullopt, {}, ready, {next}, MtpTargetLogprobs{}, completion)
                .ok());
        EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
        EXPECT_FALSE(stream->hasError());
        EXPECT_EQ(stream->getCompleteTokenIds()->completeTokenIdsVec(0), (std::vector<int>{0, 1}));
        // GPU continuation is available while CPU output is still fenced.
        EXPECT_TRUE(stream->getMtpAsyncDeviceState().last_hidden_states_gpu.is_same(next.last_hidden_states_gpu));
        verdict.set_value(commit_ok ? absl::OkStatus() : absl::InternalError("injected target commit failure"));
        components.executor->spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        EXPECT_FALSE(stream->hasPendingAsyncBookkeeping());
        EXPECT_EQ(stream->hasError(), !commit_ok);
        EXPECT_EQ(stream->getCompleteTokenIds()->completeTokenIdsVec(0),
                  commit_ok ? (std::vector<int>{0, 1, 2}) : (std::vector<int>{0, 1}));
        EXPECT_EQ(completion.get().ok(), commit_ok);
    }
}

TEST_F(MtpExecutorTest, DeviceContinuationIsPrivateAndBoundedUntilCommit) {
    MtpExecutorTestConfig config;
    config.gen_num_per_cycle = 3;
    auto components          = createMtpExecutorComponents(config);
    auto first =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto second =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {1, 0});
    const auto i32         = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
    int        next_length = 10;
    for (const auto& stream : {first, second}) {
        GenerateStream::MtpAsyncDeviceState state;
        state.next_seq_len_gpu = torch::full({1}, next_length, i32);
        stream->setMtpAsyncDeviceState(std::move(state));
        next_length += 10;
    }
    const auto                            first_epoch  = first->getMtpAsyncDeviceState().epoch;
    const auto                            second_epoch = second->getMtpAsyncDeviceState().epoch;
    StreamGroups                          groups({first, second});
    speculative::SpeculativeSamplerOutput rejected;
    rejected.accept_tokens = torch::arange(8, i32).reshape({2, 4});
    MergedOutput draft;
    draft.model_output.all_hidden_states =
        torch::arange(16, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA)).reshape({8, 2});
    draft.sampler_output.token_ids = torch::tensor({100, 200}, i32).reshape({2, 1});
    draft.sampler_output.all_probs = torch::ones({2, 4}, draft.model_output.all_hidden_states.options());

    for (const auto& lengths : {std::vector<int>{1, 4}, std::vector<int>{-2, 99}}) {
        rejected.accept_len = torch::tensor(lengths, i32);
        auto prepared = components.executor->prepareDecodeDeviceStates(groups, rejected, {}, {}, {}, draft, nullptr);
        ASSERT_EQ(prepared.size(), 2u);
        EXPECT_EQ((std::vector<int>{11}), toVec<int>(prepared[0].next_seq_len_gpu));
        EXPECT_EQ((std::vector<int>{24}), toVec<int>(prepared[1].next_seq_len_gpu));
        EXPECT_EQ((std::vector<float>{0, 1}), toVec<float>(prepared[0].last_hidden_states_gpu));
        EXPECT_EQ((std::vector<float>{14, 15}), toVec<float>(prepared[1].last_hidden_states_gpu));
        // The real commit must still see invalid input and reject it; private
        // preparation must neither sanitize that verdict nor publish state.
        EXPECT_EQ(lengths, toVec<int>(rejected.accept_len));
        EXPECT_EQ(first_epoch, first->getMtpAsyncDeviceState().epoch);
        EXPECT_EQ(second_epoch, second->getMtpAsyncDeviceState().epoch);
        EXPECT_EQ((std::vector<int>{10}), toVec<int>(first->getNextSeqLenGpu()));
        EXPECT_EQ((std::vector<int>{20}), toVec<int>(second->getNextSeqLenGpu()));
        EXPECT_FALSE(first->hasPendingAsyncBookkeeping());
        EXPECT_FALSE(second->hasPendingAsyncBookkeeping());
    }
}

TEST_F(MtpExecutorTest, EarlyDraftPreparationSurvivesPollingButNotEmptyDecode) {
    auto  components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto* draft      = components.fake_draft_model.get();
    components.executor->setDraftModel(std::move(components.fake_draft_model));
    const auto     i32 = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
    GptModelInputs input;
    input.input_lengths    = torch::ones({2}, i32);
    input.sequence_lengths = torch::tensor({63, 127}, i32);
    input.prefix_lengths   = input.sequence_lengths;
    GptModelInputs prepared;
    draft->setInputObserver([&](const GptModelInputs& value) { prepared = value; });
    components.executor->prepareNextDraftAttentionInputs(input);
    ASSERT_TRUE(draft->hasPreparedAttentionInputs());
    EXPECT_EQ(prepared.prefix_lengths.numel(), 0);
    EXPECT_TRUE(torch::equal(prepared.sequence_lengths, input.sequence_lengths));
    EXPECT_TRUE(torch::equal(input.prefix_lengths, input.sequence_lengths));

    MtpMetricsCollector metrics;
    ASSERT_TRUE(components.executor->prefillStep({}, metrics, 0).ok());
    EXPECT_TRUE(draft->hasPreparedAttentionInputs());
    // Completion or an empty scheduling round invalidates the old preparation.
    ASSERT_TRUE(components.executor->decodeStep({}, metrics).ok());
    EXPECT_FALSE(draft->hasPreparedAttentionInputs());
    EXPECT_EQ(draft->forwardCount(), 0u);
}

TEST_F(MtpExecutorTest, RankLocalContinuationPreservesAcceptedStateAndInputOwnership) {
    MtpExecutorTestConfig config;
    config.gen_num_per_cycle  = 3;
    auto           components = createMtpExecutorComponents(config);
    const auto     i32        = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
    GptModelInputs input;
    input.combo_tokens                                    = torch::tensor({30, 40}, i32);
    input.input_lengths                                   = torch::ones({2}, i32);
    input.sequence_lengths                                = torch::tensor({63, 127}, i32);
    input.prefix_lengths                                  = input.sequence_lengths;
    input.kv_cache_block_id                               = torch::arange(256, i32).reshape({1, 2, 128});
    input.kv_cache_kernel_block_id                        = input.kv_cache_block_id + 100;
    input.kv_cache_update_mapping                         = torch::ones({1, 3}, i32);
    const auto                            original_blocks = input.kv_cache_block_id.clone();
    const auto                            original_kernel = input.kv_cache_kernel_block_id.clone();
    const auto                            previous        = input.sequence_lengths + 1;
    const auto                            positions       = torch::arange(24, i32).reshape({2, 4, 3});
    speculative::SpeculativeSamplerOutput accepted;
    accepted.accept_tokens = torch::arange(8, i32).reshape({2, 4});
    MergedOutput draft;
    draft.sampler_output.token_ids       = torch::tensor({100, 200}, i32).reshape({2, 1});
    draft.model_output.all_hidden_states = torch::arange(16, i32).to(torch::kFloat32).reshape({8, 2});

    for (int count = 1; count <= 4; ++count) {
        accepted.accept_len = torch::tensor({count, 5 - count}, i32);
        auto next           = components.executor->prepareDecodeBatchState(previous,
                                                                 accepted,
                                                                 positions.reshape({-1}),
                                                                 input.kv_cache_block_id,
                                                                 input.kv_cache_kernel_block_id,
                                                                 draft,
                                                                 &input,
                                                                 /*cache_snapshot=*/true);
        EXPECT_EQ((std::vector<int>{64 + count, 133 - count}), toVec<int>(next->next_seq_lengths));
        EXPECT_EQ((std::vector<int>{count - 1, 8 - count}), toVec<int>(next->target_tokens));
        EXPECT_EQ((std::vector<int>{100, 200}), toVec<int>(next->draft_inputs.combo_tokens));
        EXPECT_EQ(
            (std::vector<float>{
                float(2 * (count - 1)), float(2 * (count - 1) + 1), float(16 - 2 * count), float(17 - 2 * count)}),
            toVec<float>(next->draft_inputs.last_hidden_states));
        EXPECT_EQ((std::vector<int>{count, count + 1, count + 2, 17 - count, 18 - count, 19 - count}),
                  toVec<int>(next->draft_inputs.combo_position_ids));
        EXPECT_FALSE(next->draft_inputs.kv_cache_update_mapping.defined());
        // A peer can compute values before the scheduling header, then advance
        // both cache tables only after the root has confirmed capacity.
        auto early = components.executor->prepareDecodeBatchState(previous,
                                                                  accepted,
                                                                  positions.reshape({-1}),
                                                                  input.kv_cache_block_id,
                                                                  input.kv_cache_kernel_block_id,
                                                                  draft,
                                                                  &input,
                                                                  /*cache_snapshot=*/false);
        EXPECT_FALSE(early->draft_inputs.kv_cache_block_id.defined());
        components.executor->advanceDecodeCacheTables(early->draft_inputs,
                                                      previous,
                                                      early->accept_lengths,
                                                      input.kv_cache_block_id,
                                                      input.kv_cache_kernel_block_id);
        EXPECT_TRUE(torch::equal(early->draft_inputs.combo_position_ids, next->draft_inputs.combo_position_ids));
        // When RTP_LLM_STREAM_ASYNC is enabled without RTP_LLM_DEVICE_INPUT,
        // expandTargetVerifyPositionIds builds CPU pinned verify_position_ids.
        auto from_cpu_positions = components.executor->prepareDecodeBatchState(
            previous,
            accepted,
            positions.reshape({-1}).cpu().pin_memory(),
            input.kv_cache_block_id,
            input.kv_cache_kernel_block_id,
            draft,
            &input,
            /*cache_snapshot=*/false);
        EXPECT_TRUE(from_cpu_positions->draft_inputs.combo_position_ids.is_cuda());
        EXPECT_TRUE(
            torch::equal(from_cpu_positions->draft_inputs.combo_position_ids, next->draft_inputs.combo_position_ids));
        EXPECT_TRUE(torch::equal(early->draft_inputs.sequence_lengths, next->draft_inputs.sequence_lengths));
        EXPECT_TRUE(torch::equal(early->draft_inputs.last_hidden_states, next->draft_inputs.last_hidden_states));
        EXPECT_TRUE(torch::equal(early->draft_inputs.kv_cache_block_id, next->draft_inputs.kv_cache_block_id));
        EXPECT_TRUE(
            torch::equal(early->draft_inputs.kv_cache_kernel_block_id, next->draft_inputs.kv_cache_kernel_block_id));
        EXPECT_TRUE(torch::equal(input.kv_cache_block_id, original_blocks));
        EXPECT_TRUE(torch::equal(input.kv_cache_kernel_block_id, original_kernel));
        EXPECT_EQ((std::vector<int>{63, 127}), toVec<int>(input.sequence_lengths));
    }
    // A rejected cache snapshot must not index an undersized table at all.
    auto no_snapshot = components.executor->prepareDecodeBatchState(previous,
                                                                    accepted,
                                                                    positions.reshape({-1}),
                                                                    input.kv_cache_block_id.narrow(2, 0, 0),
                                                                    input.kv_cache_kernel_block_id.narrow(2, 0, 0),
                                                                    draft,
                                                                    &input,
                                                                    false);
    EXPECT_FALSE(no_snapshot->draft_inputs.kv_cache_block_id.defined());
    EXPECT_FALSE(no_snapshot->draft_inputs.kv_cache_kernel_block_id.defined());
}

TEST_F(MtpExecutorTest, testSpeculativeTargetPeerCommitFailureRollsBackLocalCommit) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        if (reduction_count == 3) {
            return false;  // Simulate another TP rank failing tentative commit.
        }
        return local_ok;
    };
    auto accept_len = torch::tensor({2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find("commit failed on at least one TP rank"), std::string::npos);
    EXPECT_EQ(reduction_count, 4u);  // readiness, prepare, commit, rollback
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
    EXPECT_FALSE(target_model->speculativeTargetStateCommitted());
    EXPECT_FALSE(target_model->speculativeTargetUndoRetained());
}

TEST_F(MtpExecutorTest, DispatchStateUsesAcceptedLengths) {
    /** Rejected rows must not advance state; derive sequence lengths and hidden indexes from accepted counts. */
    const int64_t batch_size = 8;
    auto          cuda_i32   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto          cuda_i64   = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);

    auto accept_len   = torch::tensor({3, 1, 5, 2, 4, 1, 3, 2}, cuda_i32);
    auto prev_seq_len = torch::tensor({100, 200, 50, 300, 150, 400, 75, 250}, cuda_i32);
    auto next_seq_len = torch::empty({batch_size}, cuda_i32);
    auto hidden_idx   = torch::empty({batch_size}, cuda_i64);

#if USING_CUDA
    invokeMtpDispatchStatePrepare(
        accept_len, prev_seq_len, next_seq_len, hidden_idx, batch_size, at::cuda::getCurrentCUDAStream().stream());
    cudaDeviceSynchronize();
#endif

    auto expected_next = (prev_seq_len + accept_len).cpu();
    auto actual_next   = next_seq_len.cpu();
    EXPECT_TRUE(torch::equal(actual_next, expected_next)) << "next_seq_len mismatch:\n"
                                                          << actual_next << "\nvs expected:\n"
                                                          << expected_next;

    auto expected_idx = (accept_len.to(torch::kInt64) - 1).cpu();
    auto actual_idx   = hidden_idx.cpu();
    EXPECT_TRUE(torch::equal(actual_idx, expected_idx)) << "hidden_idx mismatch:\n"
                                                        << actual_idx << "\nvs expected:\n"
                                                        << expected_idx;
}

TEST_F(MtpExecutorTest, testDispatchStatePrepareBenchmark) {
    // Micro-benchmark: compare per-stream scalar ops vs batched approach
    const int64_t batch_size = 128;
    const int     iterations = 1000;
    auto          cuda_i32   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto          cuda_i64   = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);

    auto accept_len   = torch::randint(1, 5, {batch_size}, cuda_i32);
    auto prev_seq_len = torch::randint(10, 1000, {batch_size}, cuda_i32);

    // Pre-allocate output buffers
    auto next_seq_len = torch::empty({batch_size}, cuda_i32);
    auto hidden_idx   = torch::empty({batch_size}, cuda_i64);

    // Warm up
    for (int i = 0; i < 10; i++) {
#if USING_CUDA
        invokeMtpDispatchStatePrepare(
            accept_len, prev_seq_len, next_seq_len, hidden_idx, batch_size, at::cuda::getCurrentCUDAStream().stream());
#endif
    }
#if USING_CUDA
    cudaDeviceSynchronize();
#endif

    // Benchmark batched approach (fused kernel)
    auto start_batched = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
#if USING_CUDA
        invokeMtpDispatchStatePrepare(
            accept_len, prev_seq_len, next_seq_len, hidden_idx, batch_size, at::cuda::getCurrentCUDAStream().stream());
#endif
    }
#if USING_CUDA
    cudaDeviceSynchronize();
#endif
    auto end_batched = std::chrono::high_resolution_clock::now();
    auto us_batched  = std::chrono::duration_cast<std::chrono::microseconds>(end_batched - start_batched).count();

    // Benchmark per-stream scalar approach (old way)
    auto start_scalar = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
        for (int64_t j = 0; j < batch_size; j++) {
            auto al_slice     = accept_len.narrow(0, j, 1);
            auto prev_slice   = prev_seq_len.narrow(0, j, 1);
            auto next_slice   = (prev_slice + al_slice).to(torch::kInt32);
            auto hidden_slice = (al_slice - 1).to(torch::kLong);
            (void)next_slice;
            (void)hidden_slice;
        }
    }
#if USING_CUDA
    cudaDeviceSynchronize();
#endif
    auto end_scalar = std::chrono::high_resolution_clock::now();
    auto us_scalar  = std::chrono::duration_cast<std::chrono::microseconds>(end_scalar - start_scalar).count();

    double speedup = static_cast<double>(us_scalar) / static_cast<double>(us_batched);
    RTP_LLM_LOG_INFO("[dispatch-bench] batch_size=%ld iterations=%d", batch_size, iterations);
    RTP_LLM_LOG_INFO(
        "[dispatch-bench] batched: %ld us total, %.2f us/iter", us_batched, (double)us_batched / iterations);
    RTP_LLM_LOG_INFO("[dispatch-bench] scalar:  %ld us total, %.2f us/iter", us_scalar, (double)us_scalar / iterations);
    RTP_LLM_LOG_INFO("[dispatch-bench] speedup: %.1fx", speedup);
}

/** An incompatible processor fails its request; healthy requests must continue decoding. */
class IncompatibleMtpProcessor: public BaseLogitsProcessor {
public:
    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t) override {
        return std::nullopt;
    }

    bool isStateful() const override {
        return true;
    }

    MtpProcessorCapability mtpCapability() const override {
        return {MtpProcessorMode::UNSUPPORTED, "test processor has no spec-verify support"};
    }
};

TEST_F(MtpExecutorTest, testErroredSpecLogitsStreamDoesNotAbortExecutor) {
    size_t propose_step = 1;
    size_t vocab_size   = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = vocab_size;
    auto components                 = createMtpExecutorComponents(test_config);

    auto                 stream_new_tokens        = torch::tensor({{2}}, torch::kInt32);
    auto                 stream_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto                 stream_draft_token_probs = torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}});
    StreamSpecUpdateInfo spec_update_info{
        stream_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream_hidden_states, stream_draft_token_probs};

    GenerateStreamPtr stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
    stream->sampling_state_.logits_processors.push_back(std::make_shared<IncompatibleMtpProcessor>());
    stream->reportError(ErrorCode::INVALID_PARAMS, "grammar accept_token error: parser rejected token");

    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({2}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({0, 1}, torch::kInt32);
    target_output.logits =
        torch::tensor({0.1f, 0.9f, 0.2f, 0.3f, 0.7f, 0.2f, 0.1f, 0.0f}).reshape({2, 4}).to(torch::kCUDA);
    target_output.all_hidden_states = torch::tensor({0.01f, 0.02f, 0.03f, 0.04f}).reshape({2, 2});

    auto next_draft_input               = GptModelInputs{};
    auto next_draft_output              = GptModelOutputs{};
    next_draft_input.combo_tokens       = torch::tensor({3, 2}, torch::kInt32);
    next_draft_input.input_lengths      = torch::tensor({2}, torch::kInt32);
    next_draft_input.prefix_lengths     = torch::tensor({2}, torch::kInt32);
    next_draft_input.lm_output_indexes  = torch::tensor({1}, torch::kInt32);
    next_draft_input.last_hidden_states = target_output.all_hidden_states;
    next_draft_output.logits            = torch::tensor({0.2f, 0.1f, 0.8f, 0.0f}).reshape({1, 4});
    next_draft_output.all_hidden_states = torch::tensor({0.21f, 0.22f, 0.23f, 0.24f}).reshape({2, 2});

    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});
    components.fake_draft_model->setInputs({next_draft_input});
    components.fake_draft_model->setOutputs({next_draft_output});

    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4}), torch::tensor({2}, torch::kInt32).reshape({1, 1})};
    components.fake_fast_topk_sampler->setInputs({next_draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({next_draft_sampler_output});

    auto target_sampler_output      = SamplerOutput{torch::tensor({1, 2}, torch::kInt32).reshape({2, 1})};
    target_sampler_output.all_probs = torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}).reshape({2, 4});
    components.fake_sampler->setInputs({SamplerInputs{target_output.logits.clone()}});
    components.fake_sampler->setOutputs({target_sampler_output});

    auto forced_accept_tokens                    = torch::tensor({{3, 2}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = forced_accept_tokens;
    speculative_sampler_output.accept_tokens     = forced_accept_tokens.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({2}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    EXPECT_TRUE(status.ok());
    EXPECT_TRUE(stream->hasError());
}

#if USING_CUDA
TEST_F(MtpExecutorTest, ProactiveMtpKvGrowthExpandsDeviceTablesIgnoringStaleSnapshots) {
    auto cache_config = test::makeSimpleHybridMhaCacheConfig(
        /*layer_num=*/4, /*block_num=*/128, /*tokens_per_block=*/16, DataType::TYPE_FP16);
    cache_config.reuse_cache_tail_blocks     = std::numeric_limits<int>::max();
    cache_config.enable_linear_cache_reclaim = false;
    auto draft_config = test::makeSingleLayerCacheConfig(
        test::makeMhaSpec("full1", 16, DataType::TYPE_FP16, 1, 16), CacheGroupType::FULL, 128);
    cache_config.mtp_sub_configs.push_back(cache_config.mergeMTPModule(draft_config, 0, cache_config.layer_num));
    cache_config.finalizeBlockNums(128, RuntimeConfig{});

    MtpExecutorTestConfig test_config;
    test_config.max_seq_len       = 256;
    test_config.gen_num_per_cycle = 3;
    auto  components              = createMtpExecutorComponents(test_config, &cache_config);
    auto* executor = components.executor.get();
    components.model_config.max_seq_len                         = 256;
    components.model_config.attn_config.tokens_per_block        = 16;
    components.model_config.attn_config.kernel_tokens_per_block = 16;
    components.resource_context.cache_manager                   = executor->cache_manager_;
    executor->batch_stream_processor_->device_handoff_ = true;
    executor->target_commit_runner_.emplace(cuda_graph::graphGetStreamFromPool(false));
    ASSERT_TRUE(executor->is_linear_attention_model_);
    ASSERT_TRUE(executor->useDeviceInput());

    auto make_running_stream = [&](const std::vector<int>& tokens) {
        auto query                             = std::make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor(tokens, torch::kInt32);
        query->generate_config                 = std::make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 64;
        auto stream                            = std::make_shared<NormalGenerateStream>(
            query, components.model_config, components.runtime_config, components.resource_context, nullptr);
        stream->setReserveStep(4);
        stream->setIsContextStream(false);
        stream->generate_status_->status = StreamState::RUNNING;
        EXPECT_TRUE(stream->streamCacheResource().initKVBlock().ok());
        EXPECT_TRUE(stream->streamCacheResource().incrKVBlock().ok());
        return stream;
    };

    // s1 (seq=10) crosses page boundary next round (10+4+4 > 16); s2 (seq=6) is mid-page.
    auto s1 = make_running_stream({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    auto s2 = make_running_stream({1, 2, 3, 4, 5, 6});
    ASSERT_EQ(s1->streamCacheResource().kvCache().blocks(0, "full1").size(), 1u);
    ASSERT_EQ(s2->streamCacheResource().kvCache().blocks(0, "full1").size(), 1u);

    // Attach stale prior-round MTP snapshots to verify proactive gather ignores them.
    const auto cuda_i32   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto group_tags = cache_config.groupTags();
    const auto g          = static_cast<int64_t>(group_tags.size());
    for (auto& s : {s1, s2}) {
        GenerateStream::MtpAsyncDeviceState stale;
        stale.next_kv_cache_block_id_gpu        = torch::full({g, 1, 4}, 999, cuda_i32);
        stale.next_kv_cache_kernel_block_id_gpu = torch::full({g, 1, 4}, 999, cuda_i32);
        s->setMtpAsyncDeviceState(stale);
    }

    StreamGroups  groups({s1, s2});
    torch::Tensor phys   = torch::zeros({g, 2, 4}, cuda_i32);
    torch::Tensor kernel = torch::zeros({g, 2, 4}, cuda_i32);

    // Non-handoff linear-attention models must not trigger proactive MTP KV growth.
    executor->target_commit_runner_.reset();
    EXPECT_FALSE(executor->proactivelyGrowMtpKvCacheForNextRound(groups, group_tags, phys, kernel));
    EXPECT_EQ(s1->streamCacheResource().kvCache().blocks(0, "full1").size(), 1u);
    EXPECT_EQ(s2->streamCacheResource().kvCache().blocks(0, "full1").size(), 1u);
    executor->target_commit_runner_.emplace(cuda_graph::graphGetStreamFromPool(false));

    // Enabled: grows BOTH streams coalesced and returns fresh CUDA tables matching host blocks.
    ASSERT_TRUE(executor->proactivelyGrowMtpKvCacheForNextRound(groups, group_tags, phys, kernel));
    EXPECT_EQ(s1->streamCacheResource().kvCache().blocks(0, "full1").size(), 2u);
    EXPECT_EQ(s2->streamCacheResource().kvCache().blocks(0, "full1").size(), 2u);
    EXPECT_EQ(s1->streamCacheResource().kvCache().blocks(0, "linear").size(), 5u);
    EXPECT_EQ(s2->streamCacheResource().kvCache().blocks(0, "linear").size(), 5u);
    ASSERT_TRUE(phys.is_cuda() && kernel.is_cuda());
    EXPECT_EQ(phys.sizes(), (torch::IntArrayRef{g, 2, 5}));
    EXPECT_EQ(kernel.sizes(), (torch::IntArrayRef{g, 2, 5}));

    auto       phys_cpu = phys.cpu();
    const auto full_row =
        std::distance(group_tags.begin(), std::find(group_tags.begin(), group_tags.end(), "full1"));
    ASSERT_LT(full_row, static_cast<int64_t>(group_tags.size()));
    EXPECT_EQ(phys_cpu[full_row][0][0].item<int32_t>(), s1->streamCacheResource().kvCache().blocks(0, "full1")[0]);
    EXPECT_EQ(phys_cpu[full_row][0][1].item<int32_t>(), s1->streamCacheResource().kvCache().blocks(0, "full1")[1]);
    EXPECT_EQ(phys_cpu[full_row][1][0].item<int32_t>(), s2->streamCacheResource().kvCache().blocks(0, "full1")[0]);
    EXPECT_EQ(phys_cpu[full_row][1][1].item<int32_t>(), s2->streamCacheResource().kvCache().blocks(0, "full1")[1]);

    // A second call immediately after growth is a no-op.
    EXPECT_FALSE(executor->proactivelyGrowMtpKvCacheForNextRound(groups, group_tags, phys, kernel));
}

TEST_F(MtpExecutorTest, FastGreedyMtpSamplingRequiresModelOptIn) {
    auto run_case = [this](bool model_opts_in) {
        size_t                propose_step = 1;
        size_t                vocab_size   = 4;
        MtpExecutorTestConfig test_config;
        test_config.gen_num_per_cycle   = propose_step;
        test_config.vocab_size_override = vocab_size;
        auto components                 = createMtpExecutorComponents(test_config);

        auto                 stream_new_tokens        = torch::tensor({{2}}, torch::kInt32);
        auto                 stream_hidden_states     = torch::tensor({{0.03f, 0.04f}});
        auto                 stream_draft_token_probs = torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}});
        StreamSpecUpdateInfo spec_update_info{
            stream_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream_hidden_states, stream_draft_token_probs};

        GenerateStreamPtr stream = createDecodeStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
        stream->generateConfig()->do_sample = false;
        stream->generateConfig()->top_k     = 1;

        auto target_input              = GptModelInputs{};
        auto target_output             = GptModelOutputs{};
        target_input.combo_tokens      = torch::tensor({2, 3}, torch::kInt32);
        target_input.input_lengths     = torch::tensor({2}, torch::kInt32);
        target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
        target_input.lm_output_indexes = torch::tensor({0, 1}, torch::kInt32);
        target_output.logits =
            torch::tensor({0.1f, 0.9f, 0.2f, 0.3f, 0.7f, 0.2f, 0.1f, 0.0f}).reshape({2, 4}).to(torch::kCUDA);
        target_output.all_hidden_states = torch::tensor({0.01f, 0.02f, 0.03f, 0.04f}).reshape({2, 2});

        auto next_draft_input               = GptModelInputs{};
        auto next_draft_output              = GptModelOutputs{};
        next_draft_input.combo_tokens       = torch::tensor({3, 2}, torch::kInt32);
        next_draft_input.input_lengths      = torch::tensor({2}, torch::kInt32);
        next_draft_input.prefix_lengths     = torch::tensor({2}, torch::kInt32);
        next_draft_input.lm_output_indexes  = torch::tensor({1}, torch::kInt32);
        next_draft_input.last_hidden_states = target_output.all_hidden_states;
        next_draft_output.logits            = torch::tensor({0.2f, 0.1f, 0.8f, 0.0f}).reshape({1, 4});
        next_draft_output.all_hidden_states = torch::tensor({0.21f, 0.22f, 0.23f, 0.24f}).reshape({2, 2});

        std::optional<bool> observed_argmax_only;
        components.fake_target_model->setSupportsFastGreedyMtpSampling(model_opts_in);
        components.fake_target_model->forward_hook = [&observed_argmax_only](GptModelInputs& inputs) {
            observed_argmax_only = inputs.lm_head_argmax_only;
        };
        components.fake_target_model->setInputs({target_input});
        components.fake_target_model->setOutputs({target_output});
        components.fake_draft_model->setInputs({next_draft_input});
        components.fake_draft_model->setOutputs({next_draft_output});

        auto next_draft_sampler_output = spec::FastTopKSamplerOutput{
            torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4}), torch::tensor({2}, torch::kInt32).reshape({1, 1})};
        components.fake_fast_topk_sampler->setInputs({next_draft_output.logits});
        components.fake_fast_topk_sampler->setOutputs({next_draft_sampler_output});

        auto* sampler_ptr                = components.fake_sampler.get();
        auto  target_sampler_output      = SamplerOutput{torch::tensor({1, 2}, torch::kInt32).reshape({2, 1})};
        target_sampler_output.all_probs = torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}).reshape({2, 4});
        components.fake_sampler->setInputs({SamplerInputs{target_output.logits.clone()}});
        components.fake_sampler->setOutputs({target_sampler_output});

        auto accept_tokens                           = torch::tensor({{3, 2}}, torch::kInt32);
        auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
        speculative_sampler_output.accept_tokens_cpu = accept_tokens;
        speculative_sampler_output.accept_tokens     = accept_tokens.to(torch::kCUDA);
        speculative_sampler_output.accept_len_cpu    = torch::tensor({2}, torch::kInt32);
        speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
        components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

        setupFakeModels(components.executor.get(),
                        std::move(components.fake_target_model),
                        std::move(components.fake_draft_model),
                        std::move(components.fake_fast_topk_sampler),
                        std::move(components.fake_speculative_sampler),
                        std::move(components.fake_sampler));

        auto status = components.executor->process(ScheduleOutput{{stream}});
        ASSERT_TRUE(status.ok()) << status.ToString();
        ASSERT_TRUE(observed_argmax_only.has_value());
        EXPECT_EQ(*observed_argmax_only, model_opts_in);
        ASSERT_TRUE(sampler_ptr->lastAllProbsDefined().has_value());
        EXPECT_EQ(*sampler_ptr->lastAllProbsDefined(), !model_opts_in);
    };

    run_case(/*model_opts_in=*/false);
    run_case(/*model_opts_in=*/true);
}

TEST_F(MtpExecutorTest, DeviceHandoffWithoutCommitHooksUnlocksAsyncPipelineAndEplb) {
    auto cache_config = test::makeSimpleHybridMhaCacheConfig(
        /*layer_num=*/4, /*block_num=*/64, /*tokens_per_block=*/16, DataType::TYPE_FP16);
    auto draft_config = test::makeSingleLayerCacheConfig(
        test::makeMhaSpec("full1", 16, DataType::TYPE_FP16, 1, 16), CacheGroupType::FULL, 64);
    cache_config.mtp_sub_configs.push_back(cache_config.mergeMTPModule(draft_config, 0, cache_config.layer_num));
    cache_config.finalizeBlockNums(64, RuntimeConfig{});

    MtpExecutorTestConfig test_config;
    test_config.max_seq_len       = 256;
    test_config.gen_num_per_cycle = 3;
    auto  components              = createMtpExecutorComponents(test_config, &cache_config);
    auto* executor                = components.executor.get();

    // Enabling device handoff without speculative target commit hooks keeps
    // the full GPU async pipeline active while unlocking async prepare & EPLB.
    executor->device_speculative_handoff_enabled_ = true;
    EXPECT_FALSE(executor->target_commit_runner_.has_value());
    EXPECT_FALSE(executor->speculativeTargetTransactionsEnabled());
    EXPECT_TRUE(executor->deviceSpeculativeHandoffEnabled());
    EXPECT_TRUE(executor->useDeviceInput());
    EXPECT_TRUE(executor->useStreamAsync());
    EXPECT_TRUE(executor->useAsyncDeviceState());
    EXPECT_TRUE(executor->useDropBroadSync());
    EXPECT_TRUE(MtpExecutor::asyncPrepareAllowed(/*requested=*/true, executor->speculativeTargetTransactionsEnabled()));
    EXPECT_TRUE(
        MtpExecutor::validateSpeculativeTargetExecutionPolicy(executor->speculativeTargetTransactionsEnabled(), true)
            .ok());
}

TEST_F(MtpExecutorTest, OrdinaryMtpEngramTokenWindowsExpandVerifyAndStripFromDraft) {
    constexpr size_t      propose_step = 2;
    constexpr size_t      vocab_size   = 16;
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = vocab_size;
    auto components                 = createMtpExecutorComponents(test_config);
    components.model_config.attn_config.enable_engram_token_windows = true;
    components.model_config.vocab_size                              = vocab_size;

    SpeculativeExecutionConfig sp_config;
    sp_config.type              = test_config.sp_type;
    sp_config.gen_num_per_cycle = test_config.gen_num_per_cycle;
    auto* executor              = components.executor.get();
    executor->setBatchProcessor(std::make_unique<MtpBatchStreamProcessor>(
        components.model_config,
        PDSepConfig{},
        ProfilingDebugLoggingConfig{},
        executor->cache_manager_->cacheConfig(),
        sp_config,
        /*warm_up=*/false,
        /*capture_metrics_reporter=*/nullptr,
        /*device_handoff=*/false));

    // Stream prompt [7, 8, 9] + sampled anchor 10 -> complete tokens [7, 8, 9, 10],
    // initial draft token 11.
    auto                 stream_new_tokens        = torch::tensor({{10}}, torch::kInt32);
    auto                 stream_hidden_states     = torch::tensor({{0.1f, 0.2f}});
    auto                 stream_draft_token_probs = torch::zeros({1, static_cast<int64_t>(vocab_size)});
    stream_draft_token_probs[0][11]               = 1.0f;
    StreamSpecUpdateInfo spec_update_info{
        stream_new_tokens, 1, torch::tensor({11}, torch::kInt32), stream_hidden_states, stream_draft_token_probs};
    GenerateStreamPtr stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {7, 8, 9}, spec_update_info);

    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto       draft_step_out              = GptModelOutputs{};
    draft_step_out.logits                  = torch::zeros({1, static_cast<int64_t>(vocab_size)}, cuda_f32);
    draft_step_out.logits[0][12]           = 10.0f;
    draft_step_out.all_hidden_states       = torch::tensor({{0.3f, 0.4f}}, cuda_f32);

    auto target_output              = GptModelOutputs{};
    target_output.logits            = torch::zeros({3, static_cast<int64_t>(vocab_size)}, cuda_f32);
    target_output.all_hidden_states = torch::tensor({{0.1f, 0.2f}, {0.3f, 0.4f}, {0.5f, 0.6f}}, cuda_f32);

    auto post_draft_out              = GptModelOutputs{};
    post_draft_out.logits            = torch::zeros({1, static_cast<int64_t>(vocab_size)}, cuda_f32);
    post_draft_out.logits[0][13]     = 10.0f;
    post_draft_out.all_hidden_states = torch::tensor({{0.7f, 0.8f}, {0.9f, 1.0f}}, cuda_f32);

    torch::Tensor observed_target_windows;
    bool          draft_saw_engram_windows = false;
    components.fake_target_model->setSkipInputCheck(true);
    components.fake_target_model->forward_hook = [&observed_target_windows](GptModelInputs& inputs) {
        if (inputs.engram_token_windows.defined()) {
            observed_target_windows = inputs.engram_token_windows.cpu().clone();
        }
    };
    components.fake_target_model->setOutputs({target_output});

    components.fake_draft_model->setSkipInputCheck(true);
    components.fake_draft_model->forward_hook = [&draft_saw_engram_windows](GptModelInputs& inputs) {
        if (inputs.engram_token_windows.defined()) {
            draft_saw_engram_windows = true;
        }
    };
    components.fake_draft_model->setOutputs({draft_step_out, post_draft_out});

    auto draft_sample_1 = spec::FastTopKSamplerOutput{
        torch::zeros({1, static_cast<int64_t>(vocab_size)}, cuda_f32),
        torch::tensor({{12}}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA))};
    auto draft_sample_2 = spec::FastTopKSamplerOutput{
        torch::zeros({1, static_cast<int64_t>(vocab_size)}, cuda_f32),
        torch::tensor({{13}}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA))};
    components.fake_fast_topk_sampler->setInputs({draft_step_out.logits, post_draft_out.logits});
    components.fake_fast_topk_sampler->setOutputs({draft_sample_1, draft_sample_2});

    auto target_sampler_output = SamplerOutput{
        torch::tensor({{11}, {15}, {14}}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA))};
    target_sampler_output.all_probs = torch::zeros({3, static_cast<int64_t>(vocab_size)}, cuda_f32);
    components.fake_sampler->setInputs({SamplerInputs{target_output.logits.clone()}});
    components.fake_sampler->setOutputs({target_sampler_output});

    auto accept_tokens                           = torch::tensor({{11, 15, 0}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = accept_tokens;
    speculative_sampler_output.accept_tokens     = accept_tokens.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({2}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_FALSE(draft_saw_engram_windows);
    ASSERT_TRUE(observed_target_windows.defined());
    EXPECT_EQ(observed_target_windows.sizes().vec(), (std::vector<int64_t>{3, 4}));
    EXPECT_EQ(toVec<int32_t>(observed_target_windows),
              (std::vector<int32_t>{
                  10, 9,  8, 7,
                  11, 10, 9, 8,
                  12, 11, 10, 9,
              }));
    const auto next_window = stream->getMtpAsyncDeviceState().engram_token_window_gpu;
    ASSERT_TRUE(next_window.defined());
    EXPECT_EQ(toVec<int32_t>(next_window.cpu()), (std::vector<int32_t>{15, 11, 10, 9}));
}
#endif

class MtpCacheSnapshotCapacityTest: public MtpExecutorTest {
protected:
    CacheConfig makeCapacityConfig(bool second_linear = false) {
        auto linear = test::makeLinearSpec("linear", 32768, TYPE_FP16, 1, 1);
        auto full   = test::makeMhaSpec("full", 2048, TYPE_FP16, 1, 1);
        auto config = test::makeSingleLayerCacheConfig(linear, CacheGroupType::LINEAR, 16);
        if (second_linear) {
            auto other       = test::makeLinearSpec("other_linear", 65536, TYPE_FP16, 1, 1);
            config.layer_num = 3;
            config.fromGroupedSpecs({linear, other, full},
                                    {{0}, {1}, {2}},
                                    {CacheGroupType::LINEAR, CacheGroupType::LINEAR, CacheGroupType::FULL},
                                    {"linear", "other_linear", "full"});
        } else {
            config.layer_num = 2;
            config.fromGroupedSpecs(
                {linear, full}, {{0}, {1}}, {CacheGroupType::LINEAR, CacheGroupType::FULL}, {"linear", "full"});
        }
        config.seq_size_per_block = 2048;
        config.finalizeBlockNums(16, RuntimeConfig{});
        return config;
    }

    GenerateStreamPtr
    makeCapacityStream(const CacheConfig& config, int seq_length, const std::vector<size_t>& capacities) {
        ModelConfig model_config;
        model_config.max_seq_len                  = 131080;
        model_config.vocab_size                   = 4;
        model_config.num_layers                   = config.layer_num;
        model_config.attn_config.tokens_per_block = config.seq_size_per_block;
        // No pool allocation is needed to exercise the production guard.
        // An empty manager also keeps these synthetic logical rows from
        // being returned to a real pool at teardown; all IDs are null.
        auto stream = createContextStream(model_config, RuntimeConfig{}, ResourceContext{}, {0});
        stream->getCompleteTokenIds()->setSeqLength(seq_length);
        auto& resource = stream->kvCacheMutable();
        resource.initGroups(config.topologyPtr());
        for (size_t group_id = 0; group_id < config.groups().size(); ++group_id) {
            resource.setBatchBlocks(
                0, config.groups()[group_id].tag, BlockIndicesType(capacities.at(group_id), NULL_BLOCK_IDX));
        }
        return stream;
    }
};

TEST_F(MtpCacheSnapshotCapacityTest, UsesGroupSpanAndAcceptsExactEffectiveCapacity) {
    auto config = makeCapacityConfig();
    auto stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 6});
    ASSERT_EQ(config.seq_size_per_block, 2048);
    ASSERT_EQ(config.group("linear").seqSizePerBlock(), 32768);
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 6, 6, 4));

    stream->kvCacheMutable().setBatchBlocks(0, "linear", BlockIndicesType(5, NULL_BLOCK_IDX));
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 6, 6, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, UsesCanonicalTopologyOrderForCapacityChecks) {
    auto config = makeCapacityConfig();
    auto stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 6});
    EXPECT_EQ(config.groupTags(), (std::vector<std::string>{"full", "linear"}));
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 6, 6, 4));
    stream->kvCacheMutable().setBatchBlocks(0, "linear", BlockIndicesType(5, NULL_BLOCK_IDX));
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 6, 6, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, ChecksBothTableWidthsIndependently) {
    auto config = makeCapacityConfig();
    auto stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 6});
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 5, 6, 4));
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 6, 5, 4));
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 6, 6, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, BatchPaddingDoesNotExtendShortRequestsRow) {
    auto config    = makeCapacityConfig();
    auto short_row = makeCapacityStream(config, /*seq_length=*/65537, {1, 5});
    auto long_row  = makeCapacityStream(config, /*seq_length=*/65537, {1, 64});
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({long_row}, config, 64, 64, 4));
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({short_row, long_row}, config, 64, 64, 4));
    short_row->kvCacheMutable().setBatchBlocks(0, "linear", BlockIndicesType(6, NULL_BLOCK_IDX));
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({short_row, long_row}, config, 64, 64, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, ChecksEachLinearGroupsOwnSpanAndRow) {
    auto config = makeCapacityConfig(/*second_linear=*/true);
    auto stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 6, 5});
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 6, 6, 4));
    stream->kvCacheMutable().setBatchBlocks(0, "other_linear", BlockIndicesType(4, NULL_BLOCK_IDX));
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 6, 6, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, PendingCommitUsesPublishedBoundAndRequiresIt) {
    auto config = makeCapacityConfig();
    auto stream = makeCapacityStream(config, /*seq_length=*/32768, {1, 4});
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 5, 5, 4));

    GenerateStream::MtpAsyncDeviceState state;
    state.next_seq_len_upper_bound = 32769;
    stream->setMtpAsyncDeviceState(state);
    stream->incPendingAsyncBookkeeping();
    auto release_pending =
        std::shared_ptr<void>(nullptr, [stream](void*) { stream->decPendingAsyncBookkeepingAndMaybeRelease(); });
    // Host length still fits four slots, but the device-side sequence may
    // already have crossed the checkpoint boundary and needs a fifth.
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 5, 5, 4));
    stream->kvCacheMutable().setBatchBlocks(0, "linear", BlockIndicesType(5, NULL_BLOCK_IDX));
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 5, 5, 4));
    state.next_seq_len_upper_bound = -1;
    stream->setMtpAsyncDeviceState(state);
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 5, 5, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, OnlyStateBlockGroupsNeedProposalReserve) {
    auto config = makeCapacityConfig();
    auto stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 1});
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 1, 1, 4));
    // Replay keeps canonical state without reserving proposal slots.
    const auto linear_group_id     = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay.group_ids = {linear_group_id};
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 1, 1, 4));

    // An opaque PLE state group still needs candidate slots alongside replay.
    auto groups = config.groups();
    auto& group = groups[config.topology().groupIdForTag("full")];
    auto state = test::makeTestFixedStateSpec(group.seqSizePerBlock());
    state->tag = group.tag;
    group.spec = std::move(state);
    group.policy = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    config.setTopology(std::move(groups), config.topology().layers());
    stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 1});
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 36, 36, 4));
    stream->kvCacheMutable().setBatchBlocks(0, "full", BlockIndicesType(36, NULL_BLOCK_IDX));
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, 36, 36, 4));
}

TEST_F(MtpExecutorTest, testRawTargetLogprobsSelectAcceptedReplacementAndBonusRows) {
    // Target p differs from the residual used to draw a replacement token.
    // Dense row 1 is rejected; rows 4..6 are accepted plus the bonus of another request.
    for (auto device : {torch::kCPU, torch::kCUDA}) {
        auto          options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        SamplerOutput target;
        target.all_probs         = torch::tensor({{0.7f, 0.2f, 0.1f},
                                                  {0.1f, 0.6f, 0.3f},
                                                  {0.2f, 0.3f, 0.5f},
                                                  {0.4f, 0.5f, 0.1f},
                                                  {0.3f, 0.1f, 0.6f},
                                                  {0.2f, 0.7f, 0.1f},
                                                  {0.6f, 0.3f, 0.1f},
                                                  {0.2f, 0.2f, 0.6f}},
                                         options);
        target.all_probs_indices = torch::tensor({{10, 30, 50},
                                                  {50, 10, 30},
                                                  {30, 50, 10},
                                                  {10, 50, 30},
                                                  {50, 30, 10},
                                                  {30, 10, 50},
                                                  {50, 10, 30},
                                                  {30, 50, 10}},
                                                 options.dtype(torch::kInt32));
        auto emitted             = torch::tensor({10, 30, -1, -1, 10, 30, 50, -1}, options.dtype(torch::kInt32));
        auto logits              = torch::zeros({8, 51}, options)
                          .scatter_(1, target.all_probs_indices.to(torch::kLong), target.all_probs)
                          .log();
        for (bool packed : {false, true}) {
            auto map             = torch::tensor({0, 1, 4, 5, 6}, options.dtype(torch::kInt64));
            auto captured_logits = packed ? logits.index_select(0, map) : logits;
            auto scores          = captureMtpDecodeTargetLogprobs(captured_logits, 2, 51);
            if (packed) {
                scores.packed_to_dense = map;
                scores.dense_row_count = logits.size(0);
            }
            EXPECT_EQ(scores.raw_logits.data_ptr(), captured_logits.data_ptr());
            EXPECT_FALSE(scores.token_logprobs.defined());
            finalizeSelectedMtpTargetLogprobs(scores, emitted, {0, 1, 4, 5, 6});
            auto expected = torch::tensor({0.7f, 0.3f, 0.6f, 0.2f, 0.6f}, options).log();
            EXPECT_TRUE(torch::allclose(scores.token_logprobs, expected));
            EXPECT_TRUE(torch::equal(
                scores.top_logprob_token_ids,
                torch::tensor({{10, 30}, {10, 30}, {10, 50}, {10, 30}, {50, 10}}, options.dtype(torch::kInt32))));
            EXPECT_TRUE(torch::allclose(
                scores.top_logprobs,
                torch::tensor({{0.7f, 0.2f}, {0.6f, 0.3f}, {0.6f, 0.3f}, {0.7f, 0.2f}, {0.6f, 0.3f}}, options).log()));
            EXPECT_FALSE(scores.raw_logits.defined());
            EXPECT_TRUE(scores.finalized());
        }
    }
}

TEST_F(MtpExecutorTest, testProcessedTargetLogprobsDenseAndCompactAgree) {
    for (auto device : {torch::kCPU, torch::kCUDA}) {
        auto options       = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        auto probabilities = torch::tensor({{0.2f, 0.0f, 0.8f}, {0.7f, 0.3f, 0.0f}}, options);
        auto ids           = torch::tensor({{4, 1, 6}, {6, 4, 1}}, options.dtype(torch::kInt32));
        auto dense         = torch::zeros({2, 8}, options).scatter_(1, ids.to(torch::kLong), probabilities);
        auto tokens        = torch::tensor({6, 4}, options.dtype(torch::kInt32));
        auto compact       = computeSamplingLogprobs(probabilities, ids, {}, tokens, 2);
        auto full          = computeSamplingLogprobs(dense, {}, {}, tokens, 2);
        EXPECT_TRUE(torch::equal(compact.token_logprobs, full.token_logprobs));
        EXPECT_TRUE(torch::equal(compact.top_logprobs, full.top_logprobs));
        EXPECT_TRUE(torch::equal(compact.top_logprob_token_ids, full.top_logprob_token_ids));
        auto absent = computeSamplingLogprobs(probabilities, ids, {}, torch::tensor({2, -1}, tokens.options()), 0);
        EXPECT_TRUE(torch::isneginf(absent.token_logprobs).all().item<bool>());
        EXPECT_EQ(absent.top_logprobs.sizes(), (torch::IntArrayRef{2, 0}));
    }
}

TEST_F(MtpExecutorTest, testRawTargetLogprobsRemainIndependentOfGreedySampling) {
    for (auto device : {torch::kCPU, torch::kCUDA}) {
        auto options  = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        auto logits   = torch::tensor({{1.0f, 3.0f, 2.0f}, {5.0f, 1.0f, 0.0f}}, options);
        auto expected = torch::log_softmax(logits, -1);
        auto scores   = captureMtpDecodeTargetLogprobs(logits, 1, 3);
        // Greedy choice is a point mass, but API logprobs still describe raw logits.
        auto emitted = torch::tensor({1, 0}, options.dtype(torch::kInt32));
        finalizeSelectedMtpTargetLogprobs(scores, emitted, {0, 1});
        EXPECT_TRUE(torch::allclose(scores.token_logprobs,
                                    expected.gather(1, emitted.to(torch::kLong).unsqueeze(1)).squeeze(1)));
        EXPECT_TRUE(torch::equal(scores.top_logprob_token_ids, emitted.unsqueeze(1)));
        EXPECT_FALSE(scores.raw_logits.defined());
    }
}

TEST_F(MtpExecutorTest, testRawTargetLogprobsEmptyContentAndTopKBounds) {
    for (auto device : {torch::kCPU, torch::kCUDA}) {
        auto          options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        SamplerOutput target;
        target.all_probs = torch::tensor({{0.5f, 0.3f, 0.2f}}, options);
        auto tokens      = torch::tensor({1}, options.dtype(torch::kInt32));
        auto empty       = captureMtpTargetLogprobs(target.all_probs.log(), 2, 3);
        finalizeSelectedMtpTargetLogprobs(empty, tokens, {});
        EXPECT_TRUE(empty.finalized());
        EXPECT_EQ(empty.token_logprobs.numel(), 0);
        EXPECT_EQ(empty.top_logprobs.sizes(), (torch::IntArrayRef{0, 2}));
        EXPECT_FALSE(empty.raw_logits.defined());
        for (int64_t k : {-1, 0, 99}) {
            auto scores = captureMtpTargetLogprobs(target.all_probs.log(), k, 3);
            finalizeSelectedMtpTargetLogprobs(scores, tokens, {0});
            EXPECT_EQ(scores.maxTopLogprobs(), k > 0 ? 3 : 0);
            EXPECT_NEAR(scores.token_logprobs.item<float>(), std::log(0.3f), 1e-6);
        }
    }
}

TEST_F(MtpExecutorTest, testDSparkExactJointSmallTopKUsesFullVocabularyTopPAndRetainsTies) {
    constexpr int64_t  batch = 4, gamma = 2, vocab = 512;
    std::vector<float> logits(batch * gamma * vocab, -100.0f);
    for (int step = 0; step < gamma; ++step) {
        int64_t row0 = step * vocab, row1 = (gamma + step) * vocab;
        int64_t row2     = (2 * gamma + step) * vocab;
        logits[row0]     = std::log(0.5f);
        logits[row0 + 1] = std::log(0.3f);
        logits[row0 + 2] = std::log(0.19f);
        logits[row0 + 3] = std::log(0.01f);
        logits[row1]     = 3.0f;
        logits[row1 + 1] = 2.0f;
        logits[row1 + 2] = 1.0f;
        for (int i = 0; i < 100; ++i)
            logits[row2 + i] = 5.0f;
        int64_t row3     = (3 * gamma + step) * vocab;
        logits[row3]     = std::log(0.6f);
        logits[row3 + 1] = std::log(0.4f);
        logits[row3 + 2] = std::log(1.0e-8f);
    }
    auto                     f32         = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto                     base_logits = torch::tensor(logits).reshape({batch * gamma, vocab}).to(torch::kCUDA);
    auto                     anchors     = torch::zeros({batch}, f32.dtype(torch::kInt32));
    auto                     temperature = torch::ones({batch}, f32);
    auto                     top_k       = torch::tensor({2, 40, 40, 3}, torch::kInt32).to(torch::kCUDA);
    auto                     top_p       = torch::tensor({0.55f, 0.2f, 0.95f, 1.0f}, torch::kFloat32).to(torch::kCUDA);
    auto                     markov      = torch::zeros({vocab, 1}, f32);
    spec::SpeculativeSampler sampler(torch::Tensor(), gamma);
    auto                     output =
        sampler.sampleDSparkDraft(base_logits, anchors, temperature, top_k, top_p, markov, markov, vocab, false, 0, 40);
    auto         q      = output.all_probs.cpu().contiguous();
    const float* values = q.data_ptr<float>();
    for (int step = 0; step < gamma; ++step) {
        const float* a = values + step * vocab;
        const float* b = values + (gamma + step) * vocab;
        const float* c = values + (2 * gamma + step) * vocab;
        const float* d = values + (3 * gamma + step) * vocab;
        EXPECT_NEAR(a[0], 0.625f, 1e-5f);
        EXPECT_NEAR(a[1], 0.375f, 1e-5f);
        for (int i = 2; i < vocab; ++i)
            EXPECT_EQ(a[i], 0.0f);
        EXPECT_NEAR(b[0], 1.0f, 1e-5f);
        for (int i = 1; i < vocab; ++i)
            EXPECT_EQ(b[i], 0.0f);
        for (int i = 0; i < 100; ++i)
            EXPECT_NEAR(c[i], 0.01f, 1e-5f);
        for (int i = 100; i < vocab; ++i)
            EXPECT_EQ(c[i], 0.0f);
        EXPECT_GT(d[2], 0.0f);
        for (int i = 3; i < vocab; ++i)
            EXPECT_EQ(d[i], 0.0f);
    }
}

#if USING_CUDA
TEST_F(MtpExecutorTest, LinearReplayLocalContinuationAdvancesMetadataAcrossPageBoundary) {
    if (!torch::cuda::is_available()) {
        GTEST_SKIP() << "CUDA is not available";
    }
    auto linear      = test::makeLinearSpec("linear", 4, TYPE_FP16, 1, 1);
    auto full        = test::makeMhaSpec("full", 4, TYPE_FP16, 1, 1);
    auto config      = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 16);
    config.layer_num = 2;
    config.fromGroupedSpecs(
        {linear, full}, {{0}, {1}}, {CacheGroupType::LINEAR, CacheGroupType::FULL}, {"linear", "full"});
    auto draft = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 16);
    config.mtp_sub_configs.push_back(config.mergeMTPModule(draft, 0, config.layer_num));
    config.finalizeBlockNums(16, RuntimeConfig{});
    const auto linear_group_id = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay       = LinearReplayPlan::create({linear_group_id}, 1, 4, {1, 1}, {1, 1}, false, TYPE_FP16, 1);

    MtpExecutorTestConfig test_config;
    test_config.num_layers                    = 2;
    test_config.gen_num_per_cycle             = 3;
    auto  components                          = createMtpExecutorComponents(test_config, &config);
    auto* executor                                 = components.executor.get();
    executor->device_speculative_handoff_enabled_  = true;
    components.resource_context.cache_manager      = executor->cache_manager_;

    auto stream =
        createDecodeStream(components.model_config,
                           components.runtime_config,
                           components.resource_context,
                           {0, 1},
                           {torch::tensor({2}, torch::kInt32).reshape({1, 1}), 1, torch::tensor({3}, torch::kInt32)});
    stream->generate_status_->status = StreamState::RUNNING;
    stream->setIsContextStream(false);
    stream->setContextPositionIds(torch::tensor({0, 1}, torch::kInt32));
    ASSERT_TRUE(stream->initKVBlock().ok());
    ASSERT_TRUE(stream->streamCacheResource().incrKVBlock().ok());

    const auto           cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    std::vector<int32_t> ids0;
    for (const auto& group : config.groups()) {
        ids0.push_back(stream->streamCacheResource().kvCache().blocks(0, group.tag).at(0));
    }
    auto           table0 = torch::tensor(ids0, cuda_i32).reshape({2, 1, 1});
    StreamGroups   streams({stream});
    TensorHolder   holder;
    GptModelInputs round0;
    round0.combo_tokens             = torch::tensor({2}, cuda_i32);
    round0.input_lengths            = torch::ones({1}, cuda_i32);
    round0.sequence_lengths         = torch::tensor({2}, cuda_i32);
    round0.prefix_lengths           = torch::tensor({2}, cuda_i32);
    round0.kv_cache_group_tags      = config.groupTags();
    round0.kv_cache_block_id        = table0;
    round0.kv_cache_kernel_block_id = table0;
    std::vector<GenerateStream::LinearReplayRound> rounds0;
    ASSERT_TRUE(
        executor->batch_stream_processor_->gatherLinearReplayInputs(streams, config, round0, holder, rounds0).ok());
    ASSERT_TRUE(round0.linear_replay.has_value());

    spec::SpeculativeSamplerOutput accepted;
    accepted.accept_len        = torch::tensor({3}, cuda_i32);
    accepted.accept_tokens     = torch::tensor({1, 2, 3, 0}, cuda_i32).reshape({1, 4});
    accepted.accept_len_cpu    = accepted.accept_len.to(torch::kCPU, true);
    accepted.accept_tokens_cpu = accepted.accept_tokens.to(torch::kCPU, true);
    accepted.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
    MergedOutput draft_output;
    draft_output.sampler_output.token_ids       = torch::tensor({4}, cuda_i32).reshape({1, 1});
    draft_output.sampler_output.all_probs       = torch::ones({1, 4}, cuda_i32.dtype(torch::kFloat32));
    draft_output.model_output.all_hidden_states = torch::zeros({4, 2}, cuda_i32.dtype(torch::kFloat32));
    const auto verify_positions                 = torch::arange(2, 6, cuda_i32);

    auto next_states = executor->prepareDecodeDeviceStates(streams,
                                                           accepted,
                                                           verify_positions,
                                                           table0,
                                                           table0,
                                                           draft_output,
                                                           &round0,
                                                           /*peer_cache_table_refresh_needed=*/false,
                                                           &rounds0);
    ASSERT_EQ(next_states.size(), 1u);
    ASSERT_NE(next_states[0].batch, nullptr);
    auto batch = next_states[0].batch;
    ASSERT_TRUE(batch->draft_inputs.linear_replay.has_value());
    EXPECT_EQ(batch->linear_replay_slot_ids, (std::vector<int32_t>{rounds0[0].lease->slot_id}));
    EXPECT_EQ(batch->linear_replay_log_banks, (std::vector<int32_t>{1 - rounds0[0].historyLogBank()}));

    // Publish window for round 0, mutate round0 in-place, and grow stream across page 0 -> page 1.
    executor->publishLinearReplayWindows(streams, *round0.linear_replay, rounds0, accepted.accept_len.clone());
    round0.linear_replay->anchor_processed_lengths.fill_(99);
    round0.linear_replay->active_block_ids.fill_(-1);
    ASSERT_TRUE(stream->streamCacheResource().incrKVBlock(/*seq_len=*/8).ok());

    std::vector<int32_t> flat_ids;
    for (const auto& group : config.groups()) {
        const auto& blks = stream->streamCacheResource().kvCache().blocks(0, group.tag);
        ASSERT_GE(blks.size(), 2u);
        flat_ids.push_back(blks.at(0));
        flat_ids.push_back(blks.at(1));
    }
    auto table1 = torch::tensor(flat_ids, cuda_i32).reshape({2, 1, 2});

    // Continued round check succeeds and refreshes active_block_ids onto page 1.
    auto                                           resumed_input = batch->draft_inputs;
    std::vector<GenerateStream::LinearReplayRound> continued_rounds;
    EXPECT_TRUE(executor->prepareContinuedLinearReplayRounds(streams, batch, resumed_input, continued_rounds));
    ASSERT_EQ(continued_rounds.size(), 1u);
    EXPECT_EQ(continued_rounds[0].historyLogBank(), 1);
    resumed_input.kv_cache_kernel_block_id = table1;
    executor->refreshLinearReplayActiveBlocks(*resumed_input.linear_replay, table1);

    // Compare bit-for-bit across all 8 tensors against fresh gatherLinearReplayInputs.
    GptModelInputs ref_input;
    ref_input.kv_cache_group_tags      = config.groupTags();
    ref_input.kv_cache_kernel_block_id = table1;
    std::vector<GenerateStream::LinearReplayRound> ref_rounds;
    ASSERT_TRUE(
        executor->batch_stream_processor_->gatherLinearReplayInputs(streams, config, ref_input, holder, ref_rounds)
            .ok());
    const auto actual_tensors   = resumed_input.linear_replay->tensors();
    const auto expected_tensors = ref_input.linear_replay->tensors();
    for (size_t i = 0; i < actual_tensors.size(); ++i) {
        EXPECT_TRUE(torch::equal(actual_tensors[i]->cpu(), expected_tensors[i]->cpu())) << "tensor index " << i;
    }

    // Mismatched expected log bank triggers safe fallback to full gather.
    auto mismatched_batch                        = std::make_shared<MtpDecodeBatchState>(*batch);
    mismatched_batch->linear_replay_log_banks[0] = 0;
    EXPECT_FALSE(executor->prepareContinuedLinearReplayRounds(streams, mismatched_batch, resumed_input, continued_rounds));
}
#endif

}  // namespace rtp_llm
