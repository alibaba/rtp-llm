#pragma once

#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/normal_engine/AsyncRunner.h"
#include "rtp_llm/cpp/normal_engine/NormalBatchStreamProcessor.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/models/eplb/ExpertBalancer.h"

namespace rtp_llm {

class KVCacheManager;
class ModelInputsLogger;
struct GptModelInitParams;

class NormalExecutor: public Executor {
public:
    explicit NormalExecutor(const EngineInitParams&                params,
                            const std::shared_ptr<KVCacheManager>& cache_manager,
                            bool                                   warm_up             = false,
                            bool                                   is_propose          = false,
                            int                                    propose_model_index = 0,
                            std::function<void()>                  profile_step_start  = nullptr,
                            std::function<void()>                  profile_step_finish = nullptr);
    ~NormalExecutor();
    absl::Status process(const ScheduleOutput& schedule_output, int64_t schedule_time_us = 0) override;
    absl::Status quiesce() override;
    void         reportMetrics(const StreamGroups&                        stream_groups,
                               RtpLLMExecutorMetricsCollector&            executor_collector,
                               RtpLLMTokenPSMetricsCollector&             tps_collector,
                               int64_t                                    tps_execute_time_us,
                               const StreamGroups::TokenCountsByPriority& token_counts_by_priority);

    void setBatchProcessor(std::unique_ptr<NormalBatchStreamProcessor> processor) {
        batch_stream_processor_ = std::move(processor);
    }

    void setModel(std::unique_ptr<ModelBase> model) {
        model_ = std::move(model);
    }

    // Test hook: if set, used to create model when py_model is None
    using ModelFactory = std::function<std::unique_ptr<ModelBase>(const GptModelInitParams&)>;
    static ModelFactory test_model_factory;

    bool updateEplbConfig(const EPLBConfig& config) override;

    int lastExecutedGraphBatch() const override {
        return last_executed_graph_batch_;
    }

    bool supportsCoordinatedSchedule() const {
        if (!useStreamAsync() && !useDropBroadSync() && !useDeviceInput()) {
            return true;
        }
        const char* allow_async = std::getenv("PDFUSION_COORD_ALLOW_ASYNC");
        return allow_async && allow_async[0] == '1' && qwen4_decode_lookahead_;
    }

protected:
    // Stream-async dispatch gate. Reuses the same env var as MtpExecutor so a
    // single launcher knob (`RTP_LLM_STREAM_ASYNC=1`) flips both paths.
    // Default off — production behaviour unchanged unless explicitly enabled.
    bool useStreamAsync() const;

    // Skip the front-loaded previous-worker sync when DROP_BROAD_SYNC=1.
    // Host stream state may still be mutating; NormalAsyncDeviceState only
    // covers sampled token and seq_len for batch-1 decode.
    bool useDropBroadSync() const;

    // Stream-async dispatch. Records sampler_event on the main stream after
    // sampler_->forward, then forks the bookkeeping worker to wait on the
    // event and run dispatch + per-stream update off the main thread.
    absl::Status dispatchOutputAsync(const StreamGroups&           stream_groups,
                                     GptModelOutputs               model_output,
                                     SamplerOutput                 sampler_output,
                                     std::shared_ptr<torch::Event> sampler_event,
                                     std::function<void()>          profile_step_finish = nullptr,
                                     std::shared_ptr<RecordedBatch> recorded_batch      = nullptr);

    bool has_engram_ = false;
    void publishNormalDeviceState(const StreamGroups& stream_groups, const SamplerOutput& sampler_output);
    void prepareGrpcNormalDeviceState(const StreamGroups& stream_groups);

    // Mirror the use_normal_device_state condition in processDecodeStreams.
    // When false, gather falls back to host accessors still mutated by the
    // worker, so callers must sync before gather.
    bool gatherCanUseDeviceState(const StreamGroups& stream_groups) const;

    // Env-gated path that moves metadata tensors to CUDA before tpSyncModelInputs.
    // This routes them through one GPU packed-buffer broadcast instead of CPU
    // execBroadcastCpu plus per-rank unpack/copy work.
    bool useDeviceInput() const;
    bool checkDeviceInput() const;
    void ensureModelInputsOnCuda(GptModelInputs& model_input, const char* tag);
    void checkModelInputsOnCuda(const GptModelInputs& model_input, const char* tag) const;

private:
    // HiSparse Host Main is a build-time cache policy: resolved once so a
    // default-OFF step never builds a row map or enters settlement.
    bool hasHostMain() const {
        return has_host_main_;
    }
    bool has_host_main_ = false;

    std::unique_ptr<ModelBase>                                               model_;
    std::unique_ptr<Sampler>                                                 sampler_;
    std::unique_ptr<NormalBatchStreamProcessor>                              batch_stream_processor_;
    std::shared_ptr<KVCacheManager>                                          cache_manager_;
    std::shared_ptr<ModelInputsLogger>                                       model_inputs_logger_;
    std::shared_ptr<ExpertBalancer>                                          expert_balancer_;
    bool                                                                     warm_up_;
    kmonitor::MetricsReporterPtr                                             metrics_reporter_ = nullptr;
    MetricsLoopReporter<RtpLLMTokenPSMetrics, RtpLLMTokenPSMetricsCollector> tps_reporter_;
    WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector> wall_tps_reporter_;
    bool    enable_detail_log_          = false;
    bool    record_aligned_dp_forwards_ = false;
    int64_t dp_forward_step_            = 0;

    bool qwen4_decode_lookahead_ = false;

    bool                  is_propose_          = false;
    int                   propose_model_index_       = 0;
    int                   tp_rank_                   = 0;
    int                   last_executed_graph_batch_ = -1;
    ParallelismConfig     parallelism_config_;
    RoleType              role_type_ = RoleType::PDFUSION;
    std::function<void()> profile_step_start_;
    std::function<void()> profile_step_finish_;

    // Stream-async worker owns a CUDA stream/thread for pinned D2H,
    // per-stream update, and KV release off the main thread.
    AsyncRunner dispatch_runner_;

    // Keeps async copy source tensors alive across release points. NormalExecutor
    // uses this for model-input H2D staging and sampler-input staging.
    TensorHolder buffer_holder_;
};

}  // namespace rtp_llm
