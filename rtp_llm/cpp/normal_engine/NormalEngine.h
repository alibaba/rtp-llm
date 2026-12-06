#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include "absl/status/status.h"
#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/engine_base/TorchProfiler.h"
#include "rtp_llm/cpp/engine_base/EngineBase.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/cache/WarmUpResult.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerBase.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPrompt.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"

namespace rtp_llm {

class NormalEngine: public EngineBase {
public:
    NormalEngine(const EngineInitParams& params, std::unique_ptr<ProposeModelEngineInitParams> propose_params);
    ~NormalEngine();

    std::shared_ptr<GenerateStream> makeStream(const std::shared_ptr<GenerateInput>& input) override;
    std::shared_ptr<GenerateStream> enqueue(const std::shared_ptr<GenerateInput>& input) override;
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
         enqueueMultiple(const std::vector<std::shared_ptr<GenerateInput>>& inputs) override;
    void enqueue(std::shared_ptr<GenerateStream>& stream) override;
    absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>& generate_input,
                                             preRunMode                            mode) override;
    absl::Status                      stop() override;

    KVCacheInfo  getCacheStatusInfo(int64_t latest_version, bool need_cache_keys) override;
    absl::Status step();
    absl::Status pp_step();
    absl::Status startLoop();
    int64_t      getLastScheduleTime() override;
    void         reportMetrics(RtpLLMEngineMetricsCollector collector) {
        if (metrics_reporter_) {
            metrics_reporter_->report<RtpLLMEngineMetrics, RtpLLMEngineMetricsCollector>(nullptr, &collector);
        }
    }
    bool updateEplbConfig(const EPLBConfig& config) override;
    void startTimelineProfiling(const std::string& trace_name, int start_step, int num_steps) override;

    bool         rlEnabled() const override;
    bool         rlPaused() const override;
    absl::Status rlPause(int64_t timeout_ms) override;
    absl::Status rlResume(int64_t timeout_ms) override;
    absl::Status rlSetModelVersion(const std::string& version, int64_t global_step) override;
    std::string  rlModelVersion() const override;
    absl::Status rlClearCache() override;
    bool         rlWeightsMapped() const override;
    bool         rlWeightsReady() const override;
    void         rlSetWeightsMapped(bool mapped) override;
    size_t       rlSetKVMapping(bool mapped) override;
    bool         rlKVCacheReady() const override;
    size_t       rlKVCacheBytes() const override;

private:
    static int calculateReserveStep(const EngineInitParams& params);

    void                            initScheduler();
    std::shared_ptr<GenerateStream> createStream(const std::shared_ptr<GenerateInput>& input);
    bool                            validateStreamForScheduling(const GenerateStreamPtr& stream) const;
    std::shared_ptr<GenerateStream> createMinFakeStream(int32_t max_new_tokens, bool prefill = false);
    WarmUpResult                    warmUp(const EngineInitParams& params);
    WarmUpResult                    prefillWarmUp(const EngineInitParams& params);
    WarmUpResult                    decodeWarmUp(const EngineInitParams& params);
    absl::StatusOr<GenerateStreamPtr> runPrefillWarmupShape(const std::shared_ptr<GenerateInput>& generate_input,
                                                            const ResourceContext& resource_context,
                                                            int                    reuse_length,
                                                            int64_t                token_budget);
    std::shared_ptr<KVCacheManager> createWarmupCacheManager();
    void                            initLoadBalance();
    absl::Status                    trySaveStepError() const;
    void                            loop();
    void                            normalizeSystemPromptCacheConfig();
    void                            initCacheManager(std::optional<WarmUpResult> warm_up_result);
    static void                     initializeAndPublishCacheManager(ResourceContext&                            resource_context,
                                                                     int&                                        kv_cache_group_num,
                                                                     RoleType                                    role_type,
                                                                     std::shared_ptr<KVCacheManager>             cache_manager,
                                                                     const std::function<bool(KVCacheManager&)>& initializer);
    absl::Status                    initSystemPrompt();
    size_t                            reserveStepForStream(bool is_prefill_only) const;
    std::shared_ptr<GenerateInput>  makeFakeInput(size_t seq_len);
    size_t                          getWarmUpInputLength() const;
    static size_t warmUpReservedBlockCount(size_t seq_len, size_t reserve_tokens, size_t tokens_per_block);
    static bool   shouldEarlyReturnEmptyBatch(bool streams_empty, int64_t tp_size);
    static bool   shouldAddMtpFakePrefill(bool has_prefill, bool use_batch_decode_scheduler, int64_t dp_size);
    void          mayAddFakeStream(std::list<GenerateStreamPtr>& streams, bool global_prefill = false, bool coordinated = false);

    void initExecutor(const EngineInitParams& params);
    void initRlMode(const EngineInitParams& params);

    absl::Status rlCheckpoint();
    absl::Status rlEnterPausedState();
    bool         rlAdmitStreamLocked(const GenerateStreamPtr& stream);

    bool isMTPEagle() override;
    bool isEagle() override;
    bool isDSpark() override;

private:
    autil::ThreadPtr                              loop_thread_;
    std::atomic<bool>                             running_{false};
    std::unique_ptr<Executor>                     executor_;
    ModelConfig                                   model_config_;
    py::object                                    custom_output_selector_;
    ParallelismConfig                             parallelism_config;
    RuntimeConfig                                 runtime_config;
    EPLBConfig                                    eplb_config;
    PDSepConfig                                   pd_sep_config;
    ProfilingDebugLoggingConfig                   profiling_debug_logging_config;
    KVCacheConfig                                 kv_cache_config;
    CacheStoreConfig                              cache_store_config;

    SpeculativeExecutionConfig                    sp_config;
    kmonitor::MetricsReporterPtr                  metrics_reporter_;
    std::unique_ptr<ProposeModelEngineInitParams> propose_params_;
    StepWindowProfiler                            step_profiler_;
    int                                           reserve_step_ = 0;
    int64_t                                       trace_control_epoch_ = 0;
    int64_t                                       trace_model_step_id_ = 0;
    bool                                          mtp_profile_prefill_started_ = false;

    struct RlRuntimeState {
        mutable std::mutex      mutex;
        std::condition_variable cv;
        bool                    enabled             = false;
        bool                    world_vote          = false;
        bool                    pause_requested     = false;
        bool                    paused              = false;
        bool                    failed              = false;
        bool                    kv_ready            = true;
        bool                    weights_mapped      = true;
        bool                    weights_initialized = true;
        std::string             model_version;
        int64_t                 global_step         = 0;
    };
    RlRuntimeState rl_;
};

}  // namespace rtp_llm
