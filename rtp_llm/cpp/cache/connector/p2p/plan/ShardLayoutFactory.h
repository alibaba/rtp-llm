#pragma once

#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/ShardLayout.h"
#include "rtp_llm/cpp/config/RoleTypes.h"

#include <memory>
#include <string>
#include <vector>

namespace rtp_llm {

/// @brief 从真实的 CacheTopology + ParallelismConfig 构造 ShardLayout。
///
/// 这是 planner 与线上配置之间唯一的接缝：把 CacheTopology 里每个 GroupBase 的 policy /
/// spec 类型 / 字节尺寸抄进 ShardLayout::GroupLayout，并按 spec 类型和角色补出
/// head_shard_count 与 pre_sliced。纯函数、无 IO。
class ShardLayoutFactory {
public:
    /// @brief 构造本端布局。
    /// @param role 决定 pre_sliced —— OpaqueKVCacheSpec::isPrefillCpSliced 只对 PREFILL 为真，
    ///        即只有 prefill 的 spec 本身被切成 1/cp_size，decode 持整块。
    static ShardLayout fromTopology(const CacheTopology&     topology,
                                    const ParallelismConfig& pc,
                                    RoleType                 role,
                                    size_t                   cache_key_tokens_per_block,
                                    bool                     local_full_page_rr = false) {
        ShardLayout layout;
        layout.pc = pc;
        layout.pc.role_type = role;
        layout.cache_key_tokens_per_block = cache_key_tokens_per_block;
        layout.local_full_page_rr         = local_full_page_rr;

        for (const GroupBase& group : topology.groups()) {
            ShardLayout::GroupLayout g;
            g.policy                = group.policy;
            g.kv_block_stride_bytes = group.kvBlockStrideBytes();
            g.kv_scale_stride_bytes = group.kvScaleStrideBytes();
            g.seq_size_per_block    = group.seqSizePerBlock();
            if (group.spec) {
                g.spec_type             = group.spec->type;
                g.k_block_payload_bytes = group.spec->k_block_payload_bytes();
                const auto& transfer    = group.spec->tp_transfer;
                if (transfer.mode == TpCacheTransferMode::LINEAR_QKV) {
                    g.linear_q_row_bytes  = transfer.q_row_bytes;
                    g.linear_k_row_bytes  = transfer.k_row_bytes;
                    g.linear_v_row_bytes  = transfer.v_row_bytes;
                    g.linear_history_rows = transfer.history_rows;
                }
            }
            if (auto mha_spec = std::dynamic_pointer_cast<const MHAKVCacheSpec>(group.spec)) {
                g.global_kv_heads = mha_spec->globalKvHeads();
            }
            layout.groups[group.tag] = g;
        }

        // head_shard_count 依赖 pc + spec_type，必须在 groups 填好之后算。
        layout.deriveHeadShardCounts();

        // pre_sliced 是角色属性：仅 PREFILL 角色、且该 group 的 CP 字节切分生效时，
        // spec 自身已被切成 1/cp_size（OpaqueKVCacheSpec 里的 `entries /= cp_size`）。
        const bool is_prefill_role = role == RoleType::PREFILL;
        for (auto& [tag, g] : layout.groups) {
            g.pre_sliced = is_prefill_role && layout.effectiveSlice(tag) != CpBlockSliceMode::NONE;
        }
        return layout;
    }
};

}  // namespace rtp_llm
