#pragma once

#include "rtp_llm/cpp/cache/connector/p2p/LayerCacheBuffer.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/TransferPlan.h"

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace rtp_llm {

/// @brief worker 执行一条 route 所需的全部信息，**已投影到本侧**。
///
/// 由 P2PConnector 从 TransferRoutePB 解出后交给 worker。worker 不再推导任何映射：
/// 它只负责按 partition / slice 取出字节，用 route_id 命名 key，发到 / 收自指定端点。
struct P2PWorkerRoute {
    int         route_id = 0;
    std::string cache_tag;

    /// 本侧的 head 维切分与 CP 字节切分。
    PartitionSpec partition;
    SliceSpec     slice;

    /// 本 route 的本侧每层 buffer（cache_key -> block_id 已由 rank0 解析好）。
    /// Read 的 Decode 接收侧、Write 的 Decode 发送侧和 Prefill 接收侧均显式提供。
    /// Read 的 Prefill 发送侧为空，使用 writeByLayerTag 按 chunk 发布的本地块。
    std::vector<std::shared_ptr<LayerCacheBuffer>> layer_buffers;

    /// 发送侧目的端点（由 peer_index 在 peer_workers 里解析）：Read 的 Prefill / Write 的 Decode。
    /// 接收侧不使用这两个字段。
    std::string dst_ip;
    uint32_t    dst_port = 0;
    std::set<int> prefill_layer_ids;
    // Empty means that the worker publishes every local key for this route.
    std::set<int64_t> prefill_cache_keys;
    size_t        slice_payload_bytes = 0;
    bool          linear_qkv_segments = false;

    // For split checkpoints, several wire routes originate from a single packed P buffer.
    std::string storage_tag;

    bool sendsLayer(int layer_id, const std::string& tag) const {
        return (storage_tag.empty() ? cache_tag : storage_tag) == tag && (prefill_layer_ids.empty() || prefill_layer_ids.count(layer_id) != 0);
    }
};

/// @brief 一个 worker 收到的完整指令集。
struct P2PWorkerRoutePlan {
    std::vector<P2PWorkerRoute> routes;
    /// 计划摘要，进入传输 key。两侧 plan 分歧时 key 不匹配 ⇒ 退化为 recv 超时而非拷错字节。
    uint64_t plan_digest = 0;

    bool empty() const {
        return routes.empty();
    }

    /// 某个 tag 上有多少条 route —— Read 的 Prefill 发送侧用它把 outstanding 阈值按「层」而非
    /// 「传输次数」计量，否则一层的 route 会填满窗口、per-layer overlap 塌成 1 层。
    int routeCountForLayer(int layer_id, const std::string& tag) const {
        int n = 0;
        for (const auto& r : routes) {
            if (r.sendsLayer(layer_id, tag)) {
                ++n;
            }
        }
        return n;
    }
};

}  // namespace rtp_llm
