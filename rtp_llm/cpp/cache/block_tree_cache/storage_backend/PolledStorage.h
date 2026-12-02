#pragma once

#include "block_tree_cache.h"

#include <memory>

namespace rtp_llm {
class StorageBackend;

namespace c_api {
std::shared_ptr<StorageBackend> makeHostStorage(btc_cache& cache, const btc_config& config);
std::shared_ptr<StorageBackend> makeDriverStorage(btc_cache& cache, const btc_storage_driver_v1& driver);
void releaseDriverBuffers(StorageBackend& storage, btc_operation operation);
}  // namespace c_api
}  // namespace rtp_llm
