#pragma once

#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferBackendConfig.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include <algorithm>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace rtp_llm {

class WritebackStepTracker;

// P2P wire layer ids are global: main layers keep their global ids and
// draft modules follow at p2pLayerOffset(config, m). Each stage publishes only
// the layers its window [global_layer_begin, global_layer_begin + stage_layer_count) covers.
inline int p2pLayerOffset(const CacheConfig& config, size_t module_id) {
    if (module_id == 0) {
        return 0;
    }
    size_t offset = config.mainLayerNum();
    for (size_t i = 1; i < module_id; ++i) {
        offset += config.moduleTopology(i).layers().size();
    }
    RTP_LLM_CHECK(offset <= static_cast<size_t>(std::numeric_limits<int>::max()));
    return static_cast<int>(offset);
}

inline std::vector<int> p2pLayerIdsForGroup(const CacheConfig& config,
                                            const GroupBase&   group,
                                            size_t             layer_end = std::numeric_limits<size_t>::max()) {
    if (group.module_id > 0 && !config.ownsLocalDraft()) {
        return {};
    }
    auto      layers = config.layerIdsForGroup(group.tag);
    const int offset = group.module_id == 0 ? 0 : p2pLayerOffset(config, group.module_id);
    if (offset != 0) {
        for (auto& layer : layers) {
            layer += offset;
        }
    }
    layers.erase(std::find_if(layers.begin(),
                              layers.end(),
                              [layer_end](int layer) { return static_cast<size_t>(layer) >= layer_end; }),
                 layers.end());
    return layers;
}

inline constexpr size_t kMaxWritebackRequestEntries = 1024 * 1024;

inline bool validWritebackMaxKvRatio(double max_ratio) {
    return max_ratio >= 0.0 && max_ratio <= 1.0;
}

inline int64_t getP2PTransferListenPort(int64_t cache_store_listen_port) {
    // Reuse the reserved per-worker slot right after cache_store_listen_port.
    // Keep port 0 unchanged so tests can still request an ephemeral port.
    return cache_store_listen_port > 0 ? cache_store_listen_port + 1 : cache_store_listen_port;
}

struct P2PConnectorSchedulerConfig {
    int64_t                            load_cache_timeout_ms = 5000;
    std::vector<std::string>           worker_grpc_addrs;
    std::vector<std::string>           worker_addrs;
    std::string                        pipeline_layout;
    int64_t                            p2p_lease_query_timeout_ms          = 500;
    int64_t                            p2p_cancel_broadcast_timeout_ms     = 1000;
    int64_t                            p2p_cancelled_keys_ttl_ms           = 3600 * 1000;
    bool                               p2p_writeback_require_device_prefix = true;
    double                             p2p_writeback_max_kv_ratio          = 0.3;
    std::shared_ptr<const CacheConfig> cache_config;
    bool                               local_full_page_rr        = false;
    int                                decode_transfer_layer_end = std::numeric_limits<int>::max();
    size_t                             transfer_layer_count      = std::numeric_limits<size_t>::max();

    size_t transferBlockBytesForGroup(const GroupBase& group) const {
        const auto count = p2pLayerIdsForGroup(*cache_config, group, transfer_layer_count).size();
        if (count == 0) {
            return 0;
        }
        const auto kv    = group.kvBlockStrideBytes();
        const auto scale = group.kvScaleStrideBytes();
        const auto limit = std::numeric_limits<size_t>::max();
        RTP_LLM_CHECK(scale <= limit - kv && kv + scale <= limit / count);
        return count * (kv + scale);
    }

    std::map<std::string, size_t> physical_block_bytes_by_group;
    int64_t                       cache_key_hash_seed = 0;
    int                           cp_rank             = 0;
    int                           cp_size             = 1;

    // TP-only planning mirrors the peer layout. PP planning uses the actual
    // stage descriptions carried by GetPeerInfo and StartLoad.
    ParallelismConfig parallelism_config;
    RoleType          role_type = RoleType::PDFUSION;

    static P2PConnectorSchedulerConfig create(const RuntimeConfig&     runtime_config,
                                              const CacheStoreConfig&  cache_store_config,
                                              const ParallelismConfig& parallelism_config,
                                              const PDSepConfig&       pd_sep_config) {
        P2PConnectorSchedulerConfig config;
        config.parallelism_config                  = parallelism_config;
        config.role_type                           = pd_sep_config.role_type;
        config.load_cache_timeout_ms               = pd_sep_config.load_cache_timeout_ms;
        config.worker_grpc_addrs                   = runtime_config.worker_grpc_addrs;
        config.worker_addrs                        = runtime_config.worker_addrs;
        config.p2p_lease_query_timeout_ms          = cache_store_config.p2p_lease_query_timeout_ms;
        config.p2p_cancel_broadcast_timeout_ms     = cache_store_config.p2p_cancel_broadcast_timeout_ms;
        config.p2p_cancelled_keys_ttl_ms           = cache_store_config.p2p_cancelled_keys_ttl_ms;
        config.p2p_writeback_require_device_prefix = cache_store_config.p2p_writeback_require_device_prefix;
        config.p2p_writeback_max_kv_ratio          = cache_store_config.p2p_writeback_max_kv_ratio;
        return config;
    }
};

struct P2PConnectorWorkerConfig {
    transfer::TransferBackendConfig transfer_backend_config;

    int p2p_prefill_sender_thread_count = 4;
    int p2p_prefill_sender_queue_size   = 10000;

    int64_t p2p_cancelled_keys_ttl_ms = 3600 * 1000;
    int64_t load_cache_timeout_ms     = 5000;

    int64_t                            tp_size            = 1;
    int64_t                            tp_rank            = 0;
    uint32_t                           layer_all_num      = 0;
    uint32_t                           global_layer_begin = 0;
    std::shared_ptr<const CacheConfig> cache_config;

    size_t transferLayerCount() const {
        if (!cache_config) {
            return 0;
        }
        const size_t available =
            cache_config->stage_layer_count == 0 ?
                cache_config->layer_all_num() :
                static_cast<size_t>(cache_config->global_layer_begin) + cache_config->stage_layer_count;
        return layer_all_num == 0 ? available : std::min<size_t>(available, layer_all_num);
    }

    // Wire ids are global; a layer belongs to this stage when it falls inside
    // the stage window [global_layer_begin, begin + stage_layer_count).
    std::optional<int> stageLayerForGlobal(uint32_t global_layer_id) const {
        if (!cache_config || !cache_config->ownsLayer(global_layer_id)) {
            return std::nullopt;
        }
        return static_cast<int>(global_layer_id);
    }

    bool ownsGroupOnLayer(int layer_id, const std::string& tag) const {
        if (!cache_config || layer_id < 0) {
            return false;
        }
        const auto module = cache_config->hasGroup(tag) ? cache_config->group(tag).module_id : 0;
        if (module > 0 && !cache_config->ownsLocalDraft()) {
            return false;
        }
        const int   offset = module == 0 ? 0 : p2pLayerOffset(*cache_config, module);
        const int   local  = layer_id - offset;
        const auto& layers = cache_config->moduleTopology(module).layers();
        if (local < 0 || static_cast<size_t>(local) >= layers.size()) {
            return false;
        }
        const auto& tags = layers[local].group_tags;
        return std::find(tags.begin(), tags.end(), tag) != tags.end();
    }

    int cp_size = 1;

    size_t writeback_max_request_entries = kMaxWritebackRequestEntries;

    static P2PConnectorWorkerConfig create(const CacheStoreConfig&  cache_store_config,
                                           const PDSepConfig&       pd_sep_config,
                                           const ParallelismConfig& parallelism_config,
                                           uint32_t                 layer_all_num,
                                           size_t                   llm_kv_block_size_bytes) {
        P2PConnectorWorkerConfig config;
        config.load_cache_timeout_ms                            = pd_sep_config.load_cache_timeout_ms;
        config.p2p_prefill_sender_thread_count                  = cache_store_config.p2p_prefill_sender_thread_count;
        config.p2p_prefill_sender_queue_size                    = cache_store_config.p2p_prefill_sender_queue_size;
        config.transfer_backend_config.cache_store_rdma_mode    = pd_sep_config.cache_store_rdma_mode;
        config.transfer_backend_config.messager_io_thread_count = cache_store_config.messager_io_thread_count;
        config.transfer_backend_config.messager_worker_thread_count = cache_store_config.messager_worker_thread_count;
        config.transfer_backend_config.rdma_max_block_pairs_per_connection =
            cache_store_config.rdma_max_block_pairs_per_connection;
        config.transfer_backend_config.cache_store_listen_port =
            getP2PTransferListenPort(pd_sep_config.cache_store_listen_port);
        config.transfer_backend_config.cache_store_rdma_listen_port = pd_sep_config.cache_store_rdma_listen_port;
        config.transfer_backend_config.cache_store_tcp_anet_rpc_thread_num =
            cache_store_config.cache_store_tcp_anet_rpc_thread_num;
        config.transfer_backend_config.cache_store_tcp_anet_rpc_queue_num =
            cache_store_config.cache_store_tcp_anet_rpc_queue_num;
        config.transfer_backend_config.cache_store_tcp_worker_queue_size =
            cache_store_config.cache_store_tcp_worker_queue_size;
        config.transfer_backend_config.rdma_transfer_worker_thread_count =
            cache_store_config.rdma_transfer_worker_thread_count;
        config.transfer_backend_config.rdma_transfer_worker_queue_size =
            cache_store_config.rdma_transfer_worker_queue_size;
        config.transfer_backend_config.p2p_rdma_enable_h2d_copy     = cache_store_config.p2p_rdma_enable_h2d_copy;
        config.transfer_backend_config.p2p_rdma_staging_total_bytes = cache_store_config.p2p_rdma_staging_total_bytes;
        config.transfer_backend_config.llm_kv_block_size_bytes      = llm_kv_block_size_bytes;
        config.transfer_backend_config.rdma_disconnect_after_deadline_ms =
            cache_store_config.p2p_transfer_not_done_resource_hold_ms;
        config.p2p_cancelled_keys_ttl_ms = cache_store_config.p2p_cancelled_keys_ttl_ms;
        config.tp_size                   = parallelism_config.tp_size;
        config.tp_rank                   = parallelism_config.tp_rank;
        config.layer_all_num             = layer_all_num;
        return config;
    }
};

struct P2PConnectorConfig {
    bool     p2p_writeback_enable = false;
    RoleType role_type            = RoleType::PDFUSION;
    int      tp_rank              = 0;

    P2PConnectorSchedulerConfig           scheduler_config;
    P2PConnectorWorkerConfig              worker_config;
    std::shared_ptr<WritebackStepTracker> writeback_step_tracker;

    int writebackWorkerIndex() const {
        const auto& pc = scheduler_config.parallelism_config;
        return static_cast<int>(pc.pp_rank * pc.tp_size) + tp_rank;
    }

    static P2PConnectorConfig create(const RuntimeConfig&     runtime_config,
                                     const CacheStoreConfig&  cache_store_config,
                                     const ParallelismConfig& parallelism_config,
                                     const PDSepConfig&       pd_sep_config,
                                     uint32_t                 layer_all_num,
                                     size_t                   llm_kv_block_size_bytes) {
        P2PConnectorConfig config;
        config.p2p_writeback_enable = cache_store_config.p2p_writeback_enable;
        config.role_type            = pd_sep_config.role_type;
        config.tp_rank              = parallelism_config.tp_rank;
        config.scheduler_config =
            P2PConnectorSchedulerConfig::create(runtime_config, cache_store_config, parallelism_config, pd_sep_config);
        config.worker_config = P2PConnectorWorkerConfig::create(
            cache_store_config, pd_sep_config, parallelism_config, layer_all_num, llm_kv_block_size_bytes);
        // Apply the same bounded fallback as the scheduler before init validates
        // the production connector, including Prefill's worker configuration.
        const auto    timeout                         = pd_sep_config.load_cache_timeout_ms;
        const int64_t normalized_timeout              = timeout > 0 ?
                                                            std::min<int64_t>(timeout, std::numeric_limits<int32_t>::max()) :
                                                            PDSepConfig{}.load_cache_timeout_ms;
        config.scheduler_config.load_cache_timeout_ms = normalized_timeout;
        config.worker_config.load_cache_timeout_ms    = normalized_timeout;
        return config;
    }
};

}  // namespace rtp_llm
