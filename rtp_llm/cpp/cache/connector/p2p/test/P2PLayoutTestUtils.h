#pragma once

#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/PipelineLayoutCodec.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/ShardLayoutFactory.h"

namespace rtp_llm::test {

inline void appendP2PTestStage(P2PPipelineLayoutPB&     layout,
                               const CacheConfig&       config,
                               const ParallelismConfig& pc,
                               RoleType                 role,
                               size_t                   key_span,
                               bool                     local_full_page_rr = false) {
    auto*      stage = layout.add_stages();
    const auto main  = config.backedModuleLayerRange(kMainCacheModuleId);
    stage->set_main_layer_begin(main.begin);
    stage->set_main_layer_count(main.size);
    for (size_t rank = 0; rank < pc.tp_size; ++rank) {
        stage->add_worker_indices(layout.worker_count() + rank);
    }
    layout.set_worker_count(layout.worker_count() + pc.tp_size);
    for (size_t id = 0; id < config.moduleCount(); ++id) {
        const auto range = config.backedModuleLayerRange(id);
        if (id != kMainCacheModuleId && range.size == 0) {
            continue;
        }
        const auto& topology = config.topology(id);
        auto        shards   = ShardLayoutFactory::fromTopology(topology, pc, role, key_span, local_full_page_rr);
        shards.use_group_cache_transfer_policy = topology.usesGroupCacheTransferPolicy();
        shards.use_mla                         = topology.use_mla;
        encodeP2PShardLayout(shards,
                             id == kMainCacheModuleId ? stage->mutable_main_shards() : stage->mutable_draft_shards());
        for (uint32_t i = range.begin; i < range.end(); ++i) {
            auto* layer = stage->add_layers();
            for (const auto& tag : topology.layer(i).group_tags) {
                layer->add_tags(tag);
            }
        }
    }
}

inline std::string singleStageP2PTestLayout(const CacheConfig&       config,
                                            const ParallelismConfig& pc,
                                            RoleType                 role,
                                            size_t                   key_span,
                                            bool                     local_full_page_rr = false) {
    P2PPipelineLayoutPB layout;
    appendP2PTestStage(layout, config, pc, role, key_span, local_full_page_rr);
    return layout.SerializeAsString();
}

}  // namespace rtp_llm::test
