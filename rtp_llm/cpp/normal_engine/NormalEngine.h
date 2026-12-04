#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include "absl/status/status.h"
#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/engine_base/TorchProfiler.h"
#include "rtp_llm/cpp/engine_base/EngineBase.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/cache/WarmUpResult.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/utils/ServingDeviceHealth.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerBase.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPrompt.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"

namespace rtp_llm {

struct AccuracyScenario;

class NormalEngine: public EngineBase {
public:
    NormalEngine(const EngineInitParams&                       params,
                 std::unique_ptr<ProposeModelEngineInitParams> propose_params);
    ~NormalEngine();

    std::shared_ptr<GenerateStream> makeStream(const std::shared_ptr<GenerateInput>& input) override;
    std::shared_ptr<GenerateStream> enqueue(const std::shared_ptr<GenerateInput>& input) override;
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
         enqueueMultiple(const std::vector<std::shared_ptr<GenerateInput>>& inputs) override;
    void enqueue(std::shared_ptr<GenerateStream>& stream) override;
    std::vector<GenerateStreamPtr> batchEnqueue(const std::vector<GenerateStreamPtr>& streams) override;
    absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>& generate_input,
                                             preRunMode                            mode) override;
    absl::Status                      stop() override;
    ErrorInfo checkHealth() const override;

    KVCacheInfo  getCacheStatusInfo(int64_t latest_version, bool need_cache_keys) override;
    absl::Status step();
    absl::Status pp_step();
    absl::Status startLoop() override;
    int64_t      getLastScheduleTime() override;
    void         reportMetrics(RtpLLMEngineMetricsCollector collector) {
        if (metrics_reporter_) {
            metrics_reporter_->report<RtpLLMEngineMetrics, RtpLLMEngineMetricsCollector>(nullptr, &collector);
        }
    }
    void startTimelineProfiling(const std::string& trace_name,
                                int                start_step,
                                int                num_steps,
                                bool               profile_light = false) override;

private:
    static int calculateReserveStep(const EngineInitParams& params);
#if USING_CUDA
    static std::vector<AccuracyScenario> accuracyScenariosForStartup(const ModelConfig& model_config,
                                                                    const RuntimeConfig& runtime_config,
                                                                    const KVCacheConfig& cache_config,
                                                                    size_t block_size,
                                                                    size_t temporary_block_num);
#endif

    void                            initScheduler();
    std::shared_ptr<GenerateStream> createStream(const std::shared_ptr<GenerateInput>& input);
    bool                            validateStreamForScheduling(const GenerateStreamPtr& stream) const;
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
    enqueuePreparedGroup(std::vector<GenerateStreamPtr> streams);
    std::shared_ptr<GenerateStream> createMinFakeStream(int32_t max_new_tokens);
    WarmUpResult                    warmUp(const EngineInitParams& params);
    WarmUpResult                    prefillWarmUp(const EngineInitParams& params);
    WarmUpResult                    decodeWarmUp(const EngineInitParams& params);
    // False means the configuration uses static decode; errors remain fatal.
    absl::StatusOr<bool>              runAttentionAccuracyCheck(const EngineInitParams& params);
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
    static void   resolveMultiDpFakeStreamNeeds(RoleType role_type,
                                                bool     is_mtp_eagle,
                                                bool     local_has_prefill,
                                                bool     local_has_decode,
                                                bool     dp_has_prefill,
                                                bool     dp_has_decode,
                                                bool&    need_prefill,
                                                bool&    need_decode,
                                                bool&    need_single_fake);
    static bool   needsDpFakeStreamSync(const ParallelismConfig& parallelism_config,
                                        const ModelConfig&       model_config,
                                        const ModelConfig*       propose_model_config = nullptr);
    void          mayAddFakeStream(std::list<GenerateStreamPtr>& streams);

    void initExecutor(const EngineInitParams& params);

    bool isMTPEagle() override;
    bool isEagle() override;
    bool isDSpark() override;

private:
    int64_t                                       previous_execution_release_us_ = 0;
    autil::ThreadPtr                              loop_thread_;
    std::atomic<bool>                             running_{false};
    bool                                          dynamic_decode_gate_enabled_ = false;
    // Serializes request-thread capture admission with stop's executor detachment.
    std::mutex                                   capture_admission_mutex_;
    std::unique_ptr<Executor>                     executor_;
    // Published once before serving; stays valid after executor detachment.
    ServingDeviceHealthPtr                        serving_device_health_;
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
};

}  // namespace rtp_llm
