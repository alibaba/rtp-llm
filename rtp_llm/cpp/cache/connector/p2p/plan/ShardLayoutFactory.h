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

        for (const auto& group : topology.groups()) {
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
            const auto state = group.policy.linear_state_layout;
            if (state == LinearStateLayout::SPLIT_REPLAY) {
                continue;  // Request-local draft workspace is never handed off.
            }
            if (state == LinearStateLayout::SPLIT_EXPORT || state == LinearStateLayout::SPLIT_CONV
                || state == LinearStateLayout::SINGLE_SSM || state == LinearStateLayout::DOUBLE_BUFFER_SSM) {
                // Describe the TP-local checkpoint on the wire, independent of D's allocator rows.
                auto add_state = [&](const std::string& tag, size_t bytes) {
                    ShardLayout::GroupLayout wire;
                    wire.policy = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
                    wire.spec_type = KVCacheSpecType::LinearAttention;
                    wire.seq_size_per_block = g.seq_size_per_block;
                    wire.kv_block_stride_bytes = wire.k_block_payload_bytes = bytes;
                    layout.groups.emplace(tag, wire);
                };
                if (state == LinearStateLayout::SPLIT_EXPORT) {
                    add_state("linear.ssm", group.spec->k_block_size_bytes());
                    add_state("linear.conv", group.spec->v_block_size_bytes());
                    // Keep packed publication available to a legacy decode allocator.
                } else {
                    add_state(state == LinearStateLayout::SPLIT_CONV ? "linear.conv" : "linear.ssm",
                              g.kv_block_stride_bytes);
                    continue;
                }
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

    static std::string localTag(const CacheTopology& topology, const std::string& wire) {
        if (wire == "linear.ssm" || wire == "linear.conv") {
            for (const auto& group : topology.groups()) {
                const auto state = group.policy.linear_state_layout;
                if (state == LinearStateLayout::SPLIT_EXPORT
                    || (wire == "linear.conv" && state == LinearStateLayout::SPLIT_CONV)
                    || (wire == "linear.ssm" && (state == LinearStateLayout::SINGLE_SSM
                                                 || state == LinearStateLayout::DOUBLE_BUFFER_SSM))) {
                    return group.tag;
                }
            }
        }
        return wire;
    }

    /// @brief 由本端布局推导对端布局（跨端协议零改动的落点，见设计文档 §3.2）。
    /// @param peer_tp_size 对端 tp_size。decode 侧取自 Meta::P2PRoutingContext::prefill_tp_size，
    ///        prefill 侧取自 decode_transfer_servers.size()。
    /// @param peer_kv_cache_sharded 对端实际是否开 KV cache CP 分片；Decode 使用握手结果，
    ///        不使用本端的 Prefill CP 配置推导对端分片。
    static ShardLayout peerOf(const ShardLayout& self,
                              int                peer_tp_size,
                              bool               peer_kv_cache_sharded,
                              RoleType           peer_role) {
        ParallelismConfig peer_pc                     = self.pc;
        peer_pc.tp_size                               = peer_tp_size;
        // method 是角色相关配置，不能从本端直接复制。planner 只需要它所表达的
        // attention TP 语义：Prefill 开启 CP 时 attention cache 不按 TP 切 head，
        // Decode 则仍按自身 TP 切 head。双方用下列规范值即可镜像还原对端布局，
        // 无需在 P2P 协议中新增 method 字段。
        if (peer_role == RoleType::PREFILL) {
            peer_pc.prefill_cp_config.method =
                peer_kv_cache_sharded ? CPRotateMethod::ALL_GATHER : CPRotateMethod::DISABLED;
        } else {
            peer_pc.prefill_cp_config.method = self.pc.prefill_cp_config.is_enabled() ?
                                                   CPRotateMethod::PREFILL_CP :
                                                   CPRotateMethod::DISABLED;
        }
        peer_pc.prefill_cp_config.kv_cache_sharded    = peer_kv_cache_sharded;
        peer_pc.prefill_cp_config.prefill_cp_size     = peer_kv_cache_sharded ?
            (peer_role == RoleType::PREFILL ? peer_tp_size : static_cast<int>(self.pc.tp_size)) : 0;
        peer_pc.role_type                             = peer_role;
        return ShardLayout::forPeer(self, peer_pc, peer_role == RoleType::PREFILL);
    }

    /// @brief 该拓扑下需要编排的 tag 列表（顺序稳定，保证两侧 route_id 一致）。
    static std::vector<std::string> tagsOf(const CacheTopology& topology) {
        std::vector<std::string> tags;
        tags.reserve(topology.groups().size());
        for (const auto& group : topology.groups()) {
            tags.push_back(group.tag);
        }
        return tags;
    }
};

}  // namespace rtp_llm
