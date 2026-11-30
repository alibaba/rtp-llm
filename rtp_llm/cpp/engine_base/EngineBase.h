#pragma once

#include <atomic>
#include <utility>

#include "absl/status/status.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerBase.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/config/EplbConfig.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include "rtp_llm/cpp/disaggregate/cache_store/NormalCacheStore.h"

namespace rtp_llm {

enum preRunMode {
    prefill_warm_up     = 0,
    decode_warm_up      = 1,
    build_system_prompt = 2
};

inline std::string preRunModeToString(preRunMode mode) {
    switch (mode) {
        case prefill_warm_up:
            return "prefill_warm_up";
        case decode_warm_up:
            return "decode_warm_up";
        case build_system_prompt:
            return "build_system_prompt";
        default:
            return "unknown pre run mode";
    }
}

class EngineBase {
public:
    EngineBase(const EngineInitParams& params);
    virtual ~EngineBase();

    void initRuntime(const EngineInitParams& params);

    void pause() {
        pause_ = true;
    }

    void restart() {
        pause_ = false;
    }

    virtual std::shared_ptr<GenerateStream> enqueue(const std::shared_ptr<GenerateInput>& input) = 0;

    virtual void enqueue(std::shared_ptr<GenerateStream>& stream) = 0;

    virtual std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
    enqueueMultiple(const std::vector<std::shared_ptr<GenerateInput>>& inputs);
    virtual std::vector<GenerateStreamPtr> batchEnqueue(const std::vector<GenerateStreamPtr>& streams);

    virtual std::shared_ptr<GenerateStream> makeStream(const std::shared_ptr<GenerateInput>& input);

    virtual absl::Status stop() = 0;

    virtual absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>& generate_input,
                                                     preRunMode                            mode) = 0;

    virtual KVCacheInfo getCacheStatusInfo(int64_t latest_version, bool need_cache_keys) = 0;

    virtual CachePrefetchResult prefetchCache(const int32_t* /*token_ids*/,
                                              size_t /*num_tokens*/,
                                              int64_t /*ttl_ms*/,
                                              std::optional<int64_t> /*request_id*/ = std::nullopt,
                                              const std::string& /*lora_id*/        = "") {
        CachePrefetchResult result;
        result.ok            = false;
        result.error_message = "prefetchCache is not supported by this engine";
        return result;
    }

    virtual const ResourceContext& resourceContext() const {
        return resource_context_;
    }

    virtual bool hasScheduler() const {
        return scheduler_ != nullptr;
    }

    virtual SchedulerBase& getScheduler() {
        return *scheduler_;
    }

    virtual int64_t getLastScheduleTime() {
        return autil::TimeUtility::currentTimeInMilliSeconds();
    }

    /** These queries describe the configured algorithm, independently of local draft ownership. */
    virtual bool isMTPEagle() {
        return false;
    }

    virtual bool isEagle() {
        return false;
    }

    virtual bool isDSpark() {
        return false;
    }

    virtual bool updateEplbConfig(const EPLBConfig& config) {
        return false;
    }
    virtual void startTimelineProfiling(const std::string& trace_name, int start_step, int num_steps) {}

    std::shared_ptr<KVCacheManager> getCacheManager() const;

protected:
    ResourceContext                resource_context_;
    int32_t                        kv_cache_group_num_ = 1;
    std::unique_ptr<SchedulerBase> scheduler_          = nullptr;
    std::atomic<bool>              pause_{false};
};

}  // namespace rtp_llm
