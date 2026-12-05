#pragma once

#include "absl/status/status.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"
#include "rtp_llm/cpp/normal_engine/ForwardCacheCompletion.h"
#include "rtp_llm/models_py/bindings/core/OpData.h"

namespace rtp_llm {

// True when this engine's cache topology installs a Host-backed Main group.
// The answer is identical on every rank, so each executor resolves it once
// at construction and a default-OFF step costs one bool load.
bool hasHostMainGroup(const std::shared_ptr<KVCacheManager>& cache_manager);

void syncLinearCopies(std::vector<TaggedBlockIdPair>& copies,
                      const CacheConfig& config,
                      const ParallelismConfig& parallelism);

absl::Status prepareLinearPrefill(GptModelInputs& model_input,
                                  const StreamGroups& groups,
                                  const ParallelismConfig& parallelism,
                                  KVCacheManager& manager,
                                  ForwardCacheCompletion& completion,
                                  std::vector<TaggedBlockIdPair>& copies);

absl::Status prepareLinearVerify(GptModelInputs& model_input,
                                  const StreamGroups& groups,
                                  const ParallelismConfig& parallelism,
                                  const CacheConfig& config,
                                  ForwardCacheCompletion& completion);

}  // namespace rtp_llm
