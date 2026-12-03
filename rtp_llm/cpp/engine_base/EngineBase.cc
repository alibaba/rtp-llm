#include "rtp_llm/cpp/engine_base/EngineBase.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/NoBlockCopy.h"
#include "autil/EnvUtil.h"
#include <stdexcept>

using namespace autil;

namespace rtp_llm {

EngineBase::EngineBase(const EngineInitParams& params) {
    initRuntime(params);
}

EngineBase::~EngineBase() {}

std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
EngineBase::enqueueMultiple(const std::vector<std::shared_ptr<GenerateInput>>& inputs) {
    throw std::runtime_error("not implemeted");
}

std::vector<GenerateStreamPtr> EngineBase::batchEnqueue(const std::vector<GenerateStreamPtr>& streams) {
    throw std::runtime_error("batch enqueue of prepared streams is not implemented");
}

std::shared_ptr<GenerateStream> EngineBase::makeStream(const std::shared_ptr<GenerateInput>& input) {
    throw std::runtime_error("not implemeted");
}

void EngineBase::initRuntime(const EngineInitParams& params) {
    const auto rank = params.parallelism_config.world_rank;
    Logger::getEngineLogger().setRank(rank);
    Logger::getEngineLogger().flush();
    size_t device_id = params.parallelism_config.world_rank % params.parallelism_config.local_world_size;
    rtp_llm::initRuntime(device_id);
    warmupNoBlockCopy();
}

std::shared_ptr<KVCacheManager> EngineBase::getCacheManager() const {
    return resource_context_.cache_manager;
}

absl::StatusOr<InsertKVCacheResult> EngineBase::insertKVCache(const std::vector<int32_t>& token_ids,
                                                              const std::string&          auth_token) {
    if (!resource_context_.cache_manager) {
        return absl::FailedPreconditionError("KVCacheManager is not available");
    }
    return resource_context_.cache_manager->insertKVCache(token_ids, auth_token);
}

}  // namespace rtp_llm
