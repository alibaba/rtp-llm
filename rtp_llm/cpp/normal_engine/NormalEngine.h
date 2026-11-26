#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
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

class FIFOScheduler;

class NormalEngine: public EngineBase {
public:
    NormalEngine(const EngineInitParams&                       params,
                 std::unique_ptr<ProposeModelEngineInitParams> propose_params,
                 bool                                          start_loop = true);
    ~NormalEngine();

    std::shared_ptr<GenerateStream> makeStream(const std::shared_ptr<GenerateInput>& input) override;
    std::shared_ptr<GenerateStream> enqueue(const std::shared_ptr<GenerateInput>& input) override;
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
         enqueueMultiple(const std::vector<std::shared_ptr<GenerateInput>>& inputs) override;
    absl::StatusOr<std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>>
    enqueuePrefillRefill(const std::vector<std::shared_ptr<GenerateInput>>& inputs,
                         int max_waiting_streams,
                         int max_streams,
                         const std::function<bool()>& can_commit);

    struct PrefillForwardTiming {
        uint64_t                              version = 0;
        std::chrono::steady_clock::time_point expected_end;
        size_t                                releasing_streams = 0;
    };

    FIFOScheduler* prefillRefillScheduler();
    PrefillForwardTiming prefillForwardTiming();
    void waitForPrefillForwardChange(uint64_t version, std::chrono::milliseconds timeout);

    void enqueue(std::shared_ptr<GenerateStream>& stream) override;
    absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>& generate_input,
                                             preRunMode                            mode) override;
    absl::Status                      stop() override;

    KVCacheInfo  getCacheStatusInfo(int64_t latest_version, bool need_cache_keys) override;
    absl::Status step();
    absl::Status startLoop();
    int64_t      getLastScheduleTime() override;
    void         reportMetrics(RtpLLMEngineMetricsCollector collector) {
        if (metrics_reporter_) {
            metrics_reporter_->report<RtpLLMEngineMetrics, RtpLLMEngineMetricsCollector>(nullptr, &collector);
        }
    }
    void startTimelineProfiling(const std::string& trace_name, int start_step, int num_steps) override;

private:
    absl::StatusOr<std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>>
    enqueueMultipleImpl(const std::vector<std::shared_ptr<GenerateInput>>& inputs,
                        std::optional<std::pair<int, int>> refill_bounds,
                        const std::function<bool()>& can_commit);
    void beginPrefillForward(const std::list<GenerateStreamPtr>& streams);
    void endPrefillForward(bool succeeded);

    struct PrefillForwardSample {
        uint64_t                            compute_tokens = 0;
        std::chrono::steady_clock::duration duration{};
    };

    void                            initScheduler();
    std::shared_ptr<GenerateStream> createStream(const std::shared_ptr<GenerateInput>& input);
    bool                            validateStreamForScheduling(const GenerateStreamPtr& stream) const;
    std::shared_ptr<GenerateStream> createMinFakeStream(int32_t max_new_tokens);
    WarmUpResult                    warmUp(const EngineInitParams& params);
    WarmUpResult                    prefillWarmUp(const EngineInitParams& params);
    WarmUpResult                    decodeWarmUp(const EngineInitParams& params);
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
    std::shared_ptr<GenerateInput>  makeFakeInput(size_t seq_len);
    size_t                          getWarmUpInputLength() const;
    static size_t                   reserveStepForStream(size_t configured_reserve_step, bool is_prefill_only);
    static size_t warmUpReservedBlockCount(size_t seq_len, size_t reserve_tokens, size_t tokens_per_block);
    static bool   shouldEarlyReturnEmptyBatch(bool streams_empty, int64_t tp_size, bool enable_ffn_disaggregate);
    static bool   shouldAddMtpFakePrefill(bool has_prefill, bool use_batch_decode_scheduler, int64_t dp_size);
    void          mayAddFakeStream(std::list<GenerateStreamPtr>& streams);

    void initExecutor(const EngineInitParams& params, std::unique_ptr<ProposeModelEngineInitParams>& propose_params);

    bool isMTPEagle() override;
    bool isEagle() override;
    bool isDSpark() override;

private:
    int64_t                                       previous_execution_release_us_ = 0;
    int64_t                                       previous_execution_begin_us_   = 0;
    std::atomic<bool>                             observe_prefill_forward_{false};
    std::mutex                                    prefill_forward_mutex_;
    std::condition_variable                       prefill_forward_changed_;
    PrefillForwardTiming                          prefill_forward_;
    std::chrono::steady_clock::time_point         prefill_forward_started_at_;
    uint64_t                                      prefill_forward_compute_tokens_ = 0;
    bool                                          prefill_forward_cold_ = false;
    std::array<PrefillForwardSample, 2>            last_prefill_forward_;
    autil::ThreadPtr                              loop_thread_;
    std::atomic<bool>                             running_{false};
    bool                                          cpu_tp_shutdown_ = false;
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
    FfnDisAggregateConfig                         ffn_disaggregate_config;
    ModelSpecificConfig                           model_specific_config;
    SpeculativeExecutionConfig                    sp_config;
    kmonitor::MetricsReporterPtr                  metrics_reporter_;
    std::unique_ptr<ProposeModelEngineInitParams> propose_params_;
    StepWindowProfiler                            step_profiler_;
    // Engine-loop counter; advances even when profiling is disabled and never resets between captures.
    int64_t execute_step_ = 0;
    int     reserve_step_ = 0;
};

}  // namespace rtp_llm
