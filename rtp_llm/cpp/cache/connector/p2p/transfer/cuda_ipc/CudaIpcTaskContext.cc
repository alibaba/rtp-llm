#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcTaskContext.h"

#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace rtp_llm {
namespace transfer {
namespace cuda_ipc {

namespace {

int64_t computeDeadlineMs(int64_t now_ms, int64_t timeout_ms) {
    if (timeout_ms <= 0) {
        return now_ms;
    }
    if (now_ms >= std::numeric_limits<int64_t>::max() - timeout_ms) {
        return std::numeric_limits<int64_t>::max();
    }
    return now_ms + timeout_ms;
}

::cuda_ipc_transfer::CudaIpcTransferErrorCodePB toPbErrorCode(TransferErrorCode code) {
    switch (code) {
        case TransferErrorCode::OK:
            return ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_NONE_ERROR;
        case TransferErrorCode::TIMEOUT:
            return ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_CONTEXT_TIMEOUT;
        case TransferErrorCode::CANCELLED:
            return ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_TASK_CANCELLED;
        case TransferErrorCode::BUFFER_MISMATCH:
        case TransferErrorCode::BUILD_REQUEST_FAILED:
            return ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_BUFFER_MISMATCH;
        case TransferErrorCode::NOT_INITIALIZED:
            return ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_NOT_INITIALIZED;
        case TransferErrorCode::QUEUE_REJECTED:
            return ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_QUEUE_REJECTED;
        case TransferErrorCode::COPY_FAILED:
            return ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_COPY_FAILED;
        default:
            return ::cuda_ipc_transfer::CUDA_IPC_TRANSFER_UNKNOWN_ERROR;
    }
}

}  // namespace

CudaIpcTaskContext::CudaIpcTaskContext(::google::protobuf::RpcController*                            controller,
                                       const ::cuda_ipc_transfer::CudaIpcLayerBlockTransferRequest*  request,
                                       ::cuda_ipc_transfer::CudaIpcLayerBlockTransferResponse*       response,
                                       ::google::protobuf::Closure*                                  done,
                                       const kmonitor::MetricsReporterPtr&                           metrics_reporter):
    controller_(controller),
    request_(request),
    response_(response),
    done_(done),
    metrics_reporter_(metrics_reporter),
    start_time_us_(currentTimeUs()) {
    if (request_) {
        unique_key_  = request_->unique_key();
        deadline_ms_ = computeDeadlineMs(currentTimeMs(), request_->timeout_ms());
    }
    collector_ = std::make_shared<TransferServerMetricsCollector>();
}

CudaIpcTaskContext::~CudaIpcTaskContext() {
    if (done_ != nullptr) {
        if (response_) {
            response_->set_error_code(::cuda_ipc_transfer::CUDA_IPC_TRANSFER_CONTEXT_DESTROYED);
            response_->set_error_message("CudaIpcTaskContext destroyed before completion");
        }
        auto* closure = done_;
        done_         = nullptr;
        closure->Run();
    }
}

void CudaIpcTaskContext::setTask(const std::shared_ptr<TransferTask>& task) {
    task_ = task;
}

const std::string& CudaIpcTaskContext::getUniqueKey() const {
    return unique_key_;
}

bool CudaIpcTaskContext::isTimeout() const {
    return currentTimeMs() >= deadline_ms_;
}

uint64_t CudaIpcTaskContext::getDeadlineMs() const {
    return static_cast<uint64_t>(deadline_ms_);
}

bool CudaIpcTaskContext::startTransfer() {
    if (!task_) {
        RTP_LLM_LOG_WARNING("CudaIpcTaskContext startTransfer: task is null, unique_key: %s", unique_key_.c_str());
        return false;
    }
    transfer_started_ = task_->startTransfer();
    return transfer_started_;
}

void CudaIpcTaskContext::coalesceSpans(std::vector<PeerCopySpan>& spans) {
    if (spans.size() <= 1) {
        return;
    }
    std::sort(spans.begin(), spans.end(), [](const PeerCopySpan& a, const PeerCopySpan& b) {
        return std::make_tuple(a.dst_dev,
                               a.src_dev,
                               a.src_region_id,
                               a.dst_region_id,
                               reinterpret_cast<uintptr_t>(a.dst),
                               reinterpret_cast<uintptr_t>(a.src))
               < std::make_tuple(b.dst_dev,
                                 b.src_dev,
                                 b.src_region_id,
                                 b.dst_region_id,
                                 reinterpret_cast<uintptr_t>(b.dst),
                                 reinterpret_cast<uintptr_t>(b.src));
    });

    size_t write_idx = 0;
    for (size_t i = 1; i < spans.size(); ++i) {
        auto&           prev  = spans[write_idx];
        const auto&     cur   = spans[i];
        const uintptr_t p_dst = reinterpret_cast<uintptr_t>(prev.dst);
        const uintptr_t p_src = reinterpret_cast<uintptr_t>(prev.src);
        const uintptr_t c_dst = reinterpret_cast<uintptr_t>(cur.dst);
        const uintptr_t c_src = reinterpret_cast<uintptr_t>(cur.src);
        // Never coalesce across distinct CUDA allocations/regions even when virtual
        // addresses are adjacent: cudaMemcpyAsync rejects copies spanning two allocations.
        if (prev.dst_dev == cur.dst_dev && prev.src_dev == cur.src_dev && prev.src_region_id == cur.src_region_id
            && prev.dst_region_id == cur.dst_region_id && p_dst + prev.len == c_dst
            && p_src + prev.len == c_src) {
            prev.len += cur.len;
        } else {
            ++write_idx;
            if (write_idx != i) {
                spans[write_idx] = cur;
            }
        }
    }
    spans.resize(write_idx + 1);
}

CudaIpcTaskContext::CopyOutcome CudaIpcTaskContext::executeCopy(CudaIpcRegionManager& region_manager,
                                                                const PeerCopyFn&     copy_fn) {
    if (!task_ || !request_) {
        last_error_message_ = "null task or request";
        return CopyOutcome::kCopyFailed;
    }

    if (collector_) {
        collector_->wait_task_run_latency_us = currentTimeUs() - start_time_us_;
    }

    // Index advertised remote IPC regions cleanly by region_id.
    std::unordered_map<uint64_t, RemoteRegionDescriptor> remote_regions;
    remote_regions.reserve(static_cast<size_t>(request_->regions_size()));
    for (const auto& reg_pb : request_->regions()) {
        RemoteRegionDescriptor desc;
        desc.region_id      = reg_pb.region_id();
        desc.device_index   = reg_pb.device_index();
        desc.region_size    = reg_pb.region_size();
        desc.has_ipc_handle = reg_pb.has_ipc_handle() && reg_pb.ipc_handle().size() == desc.ipc_handle.size();
        if (desc.has_ipc_handle) {
            std::memcpy(desc.ipc_handle.data(), reg_pb.ipc_handle().data(), desc.ipc_handle.size());
        }
        remote_regions[desc.region_id] = desc;
    }

    // Duplicate batch arrival after route already completed cleanly.
    if (task_->done() && task_->success() && task_->getBlockInfos().empty()) {
        return CopyOutcome::kOk;
    }

    const bool  has_batch_callback = task_->acceptsBatches();
    const auto& all_dst_blocks     = task_->getBlockInfos();
    batch_keys_.clear();
    if (has_batch_callback) {
        batch_keys_.reserve(all_dst_blocks.size());
    }

    struct ResolvedRegionPtr {
        void*    base_ptr = nullptr;
        int      src_dev  = 0;
        uint64_t size     = 0;
    };
    std::map<std::pair<int, uint64_t>, ResolvedRegionPtr> opened_for_task;
    int                                                   last_res_dst_dev = -1;
    uint64_t                                              last_res_reg_id  = 0;
    ResolvedRegionPtr                                     last_res_ptr{};

    const auto      local_dst_ranges = region_manager.snapshotLocalAllocRanges();
    LocalAllocRange cached_dst_range;

    std::vector<PeerCopySpan> spans;
    int64_t                   total_bytes = 0;
    int64_t                   block_count = 0;

    auto process_span = [&](int64_t          cache_key,
                            const BlockInfo& dst_info,
                            uint64_t         src_region_id,
                            uint64_t         offset,
                            uint64_t         len) -> CopyOutcome {
        if (dst_info.size_bytes == 0 || dst_info.addr == nullptr) {
            if (len == 0) {
                return CopyOutcome::kOk;
            }
            last_error_message_ = "destination block is empty while source block has size > 0";
            return CopyOutcome::kBufferMismatch;
        }
        if (len != dst_info.size_bytes) {
            last_error_message_ = "block byte size mismatch for cache_key=" + std::to_string(cache_key)
                                  + " src=" + std::to_string(len) + " dst=" + std::to_string(dst_info.size_bytes);
            return CopyOutcome::kBufferMismatch;
        }
        if (!dst_info.is_cuda) {
            last_error_message_ = "destination block is non-CUDA host memory";
            return CopyOutcome::kPeerUnsupportedFallback;
        }

        const uintptr_t dst_uptr = reinterpret_cast<uintptr_t>(dst_info.addr);
        if (!(dst_uptr >= cached_dst_range.base_addr && dst_uptr <= cached_dst_range.end_addr
              && len <= cached_dst_range.end_addr - dst_uptr)) {
            auto range_it = std::upper_bound(
                local_dst_ranges.begin(),
                local_dst_ranges.end(),
                dst_uptr,
                [](uintptr_t addr, const LocalAllocRange& r) { return addr < r.base_addr; });
            bool found_local = false;
            if (range_it != local_dst_ranges.begin()) {
                --range_it;
                if (dst_uptr >= range_it->base_addr && dst_uptr <= range_it->end_addr
                    && len <= range_it->end_addr - dst_uptr) {
                    cached_dst_range = *range_it;
                    found_local      = true;
                }
            }
            if (!found_local) {
                cached_dst_range =
                    region_manager.queryLocalAllocRange(dst_info.addr, dst_info.size_bytes, dst_info.device_index);
            }
        }
        const int dst_dev = cached_dst_range.device_index;

        if (!(last_res_dst_dev == dst_dev && last_res_reg_id == src_region_id && last_res_ptr.base_ptr != nullptr)) {
            const auto region_key  = std::make_pair(dst_dev, src_region_id);
            auto       resolved_it = opened_for_task.find(region_key);
            if (resolved_it == opened_for_task.end()) {
                auto reg_it = remote_regions.find(src_region_id);
                if (reg_it == remote_regions.end()) {
                    last_error_message_ = "missing remote region descriptor id=" + std::to_string(src_region_id);
                    return CopyOutcome::kBufferMismatch;
                }
                void*             mapped_base = nullptr;
                int               src_dev     = 0;
                std::string       resolve_err;
                PeerResolveStatus status = region_manager.resolvePeerRegionPointer(request_->sender_instance_id(),
                                                                                   request_->sender_pid(),
                                                                                   dst_dev,
                                                                                   reg_it->second,
                                                                                   &mapped_base,
                                                                                   &src_dev,
                                                                                   &resolve_err);
                if (status == PeerResolveStatus::kPeerUnsupported) {
                    last_error_message_ = resolve_err;
                    return CopyOutcome::kPeerUnsupportedFallback;
                }
                if (status != PeerResolveStatus::kOk) {
                    last_error_message_ = resolve_err;
                    return CopyOutcome::kCopyFailed;
                }
                resolved_it = opened_for_task
                                  .emplace(region_key,
                                           ResolvedRegionPtr{mapped_base, src_dev, reg_it->second.region_size})
                                  .first;
            }
            last_res_dst_dev = dst_dev;
            last_res_reg_id  = src_region_id;
            last_res_ptr     = resolved_it->second;
        }

        if (offset > last_res_ptr.size || len > last_res_ptr.size - offset) {
            last_error_message_ = "source block span exceeds advertised remote region bounds";
            return CopyOutcome::kBufferMismatch;
        }

        const void* src_ptr = static_cast<const char*>(last_res_ptr.base_ptr) + offset;
        // Coalesce contiguous runs on-the-fly (append or prepend) so pre-sorted large block pulls
        // avoid O(N) span allocations and O(N log N) sorting.
        if (!spans.empty()) {
            auto&           prev  = spans.back();
            const uintptr_t p_dst = reinterpret_cast<uintptr_t>(prev.dst);
            const uintptr_t p_src = reinterpret_cast<uintptr_t>(prev.src);
            const uintptr_t c_src = reinterpret_cast<uintptr_t>(src_ptr);
            if (prev.dst_dev == dst_dev && prev.src_dev == last_res_ptr.src_dev && prev.src_region_id == src_region_id
                && prev.dst_region_id == cached_dst_range.region_id) {
                if (p_dst + prev.len == dst_uptr && p_src + prev.len == c_src) {
                    prev.len += len;
                    total_bytes += static_cast<int64_t>(len);
                    ++block_count;
                    return CopyOutcome::kOk;
                }
                if (dst_uptr + len == p_dst && c_src + len == p_src) {
                    prev.dst = dst_info.addr;
                    prev.src = src_ptr;
                    prev.len += len;
                    total_bytes += static_cast<int64_t>(len);
                    ++block_count;
                    return CopyOutcome::kOk;
                }
            }
        }
        spans.push_back(PeerCopySpan{
            dst_info.addr, src_ptr, len, dst_dev, last_res_ptr.src_dev, src_region_id, cached_dst_range.region_id});
        total_bytes += static_cast<int64_t>(len);
        ++block_count;
        return CopyOutcome::kOk;
    };

    const int num_runs = request_->flat_run_start_keys_size();
    if (num_runs > 0) {
        if (request_->blocks_size() > 0 || request_->flat_run_counts_size() != num_runs
            || request_->flat_run_key_steps_size() != num_runs || request_->flat_run_region_ids_size() != num_runs
            || request_->flat_run_start_offsets_size() != num_runs
            || request_->flat_run_offset_steps_size() != num_runs || request_->flat_run_lens_size() != num_runs
            || request_->flat_run_device_indices_size() != num_runs) {
            last_error_message_ = "malformed flat run arrays in CUDA IPC request";
            return CopyOutcome::kBufferMismatch;
        }

        const auto& start_keys    = request_->flat_run_start_keys();
        const auto& run_counts    = request_->flat_run_counts();
        const auto& key_steps     = request_->flat_run_key_steps();
        const auto& region_ids    = request_->flat_run_region_ids();
        const auto& start_offsets = request_->flat_run_start_offsets();
        const auto& offset_steps  = request_->flat_run_offset_steps();
        const auto& run_lens      = request_->flat_run_lens();

        size_t  total_keys = 0;
        int64_t min_key    = std::numeric_limits<int64_t>::max();
        int64_t max_key    = std::numeric_limits<int64_t>::min();
        for (int r = 0; r < num_runs; ++r) {
            const uint64_t cnt = run_counts.Get(r);
            if (cnt == 0 || cnt > std::numeric_limits<size_t>::max() - total_keys) {
                last_error_message_ = "invalid flat run count in CUDA IPC request";
                return CopyOutcome::kBufferMismatch;
            }
            total_keys += static_cast<size_t>(cnt);
            const int64_t  k0 = start_keys.Get(r);
            const __int128 k1_wide =
                static_cast<__int128>(k0) + static_cast<__int128>(cnt - 1) * static_cast<__int128>(key_steps.Get(r));
            if (k1_wide < std::numeric_limits<int64_t>::min() || k1_wide > std::numeric_limits<int64_t>::max()) {
                last_error_message_ = "flat run key overflow in CUDA IPC request";
                return CopyOutcome::kBufferMismatch;
            }
            const int64_t k1 = static_cast<int64_t>(k1_wide);
            min_key          = std::min(min_key, std::min(k0, k1));
            max_key          = std::max(max_key, std::max(k0, k1));
        }

        if (!has_batch_callback && total_keys != all_dst_blocks.size()) {
            last_error_message_ = "block count mismatch between CUDA IPC request and receiver task";
            return CopyOutcome::kBufferMismatch;
        }

        bool       fast_run_matched = false;
        const auto dst_runs         = task_->cudaIpcRuns();
        if (!has_batch_callback && dst_runs && static_cast<size_t>(num_runs) == dst_runs->size()) {
            bool all_contiguous_match = true;
            for (int r = 0; r < num_runs; ++r) {
                const auto&    dr       = (*dst_runs)[static_cast<size_t>(r)];
                const uint64_t cnt      = run_counts.Get(r);
                const uint32_t len      = run_lens.Get(r);
                const int64_t  len_i64  = static_cast<int64_t>(len);
                if (start_keys.Get(r) != dr.start_key || cnt != dr.count || len != dr.len || !dr.is_cuda || len == 0
                    || (cnt > 1
                        && (key_steps.Get(r) != dr.key_step || offset_steps.Get(r) != len_i64
                            || dr.addr_step != len_i64))
                    || cnt > std::numeric_limits<size_t>::max() / len) {
                    all_contiguous_match = false;
                    break;
                }
                const size_t    total_run_bytes = static_cast<size_t>(cnt) * static_cast<size_t>(len);
                LocalAllocRange check_range{};
                auto            range_it = std::upper_bound(
                    local_dst_ranges.begin(),
                    local_dst_ranges.end(),
                    dr.start_addr,
                    [](uintptr_t addr, const LocalAllocRange& lr) { return addr < lr.base_addr; });
                if (range_it != local_dst_ranges.begin()) {
                    --range_it;
                    check_range = *range_it;
                } else {
                    check_range = region_manager.queryLocalAllocRange(
                        reinterpret_cast<const void*>(dr.start_addr), total_run_bytes, dr.dev);
                }
                if (!(dr.start_addr >= check_range.base_addr && dr.start_addr <= check_range.end_addr
                      && total_run_bytes <= check_range.end_addr - dr.start_addr)) {
                    all_contiguous_match = false;
                    break;
                }
            }
            if (all_contiguous_match) {
                for (int r = 0; r < num_runs; ++r) {
                    const auto&       dr              = (*dst_runs)[static_cast<size_t>(r)];
                    const size_t      total_run_bytes = static_cast<size_t>(dr.count) * static_cast<size_t>(dr.len);
                    const BlockInfo   run_dst_info{
                        true, dr.dev, 0, reinterpret_cast<void*>(dr.start_addr), total_run_bytes};
                    const CopyOutcome span_res = process_span(
                        dr.start_key, run_dst_info, region_ids.Get(r), start_offsets.Get(r), total_run_bytes);
                    if (span_res != CopyOutcome::kOk) {
                        return span_res;
                    }
                    block_count += static_cast<int64_t>(dr.count - 1);
                }
                fast_run_matched = true;
            }
        }

        if (!fast_run_matched) {
            const uint64_t              key_span   = static_cast<uint64_t>(max_key) - static_cast<uint64_t>(min_key);
            const bool                  use_bitset = key_span < 4000000ULL;
            std::vector<uint8_t>        seen_dense;
            std::unordered_set<int64_t> seen_sparse;
            if (use_bitset) {
                seen_dense.assign(static_cast<size_t>(key_span) + 1, 0);
            } else {
                seen_sparse.reserve(total_keys);
            }

            for (int r = 0; r < num_runs; ++r) {
                const uint64_t cnt     = run_counts.Get(r);
                const int64_t  k_step  = key_steps.Get(r);
                const uint64_t reg_id  = region_ids.Get(r);
                const int64_t  o_step  = offset_steps.Get(r);
                const uint32_t len     = run_lens.Get(r);
                int64_t        cur_key = start_keys.Get(r);
                __int128       cur_off = static_cast<__int128>(start_offsets.Get(r));

                for (uint64_t j = 0; j < cnt; ++j) {
                    if (use_bitset) {
                        const size_t idx =
                            static_cast<size_t>(static_cast<uint64_t>(cur_key) - static_cast<uint64_t>(min_key));
                        if (seen_dense[idx] != 0) {
                            last_error_message_ =
                                "duplicate cache_key=" + std::to_string(cur_key) + " in CUDA IPC request";
                            return CopyOutcome::kBufferMismatch;
                        }
                        seen_dense[idx] = 1;
                    } else if (!seen_sparse.insert(cur_key).second) {
                        last_error_message_ = "duplicate cache_key=" + std::to_string(cur_key) + " in CUDA IPC request";
                        return CopyOutcome::kBufferMismatch;
                    }

                    if (cur_off < 0) {
                        last_error_message_ = "negative offset in CUDA IPC flat run";
                        return CopyOutcome::kBufferMismatch;
                    }

                    auto dst_it = all_dst_blocks.find(cur_key);
                    if (dst_it == all_dst_blocks.end()) {
                        if (has_batch_callback) {
                            cur_key = static_cast<int64_t>(static_cast<__int128>(cur_key) + k_step);
                            cur_off += o_step;
                            continue;
                        }
                        last_error_message_ =
                            "unexpected cache_key=" + std::to_string(cur_key) + " in CUDA IPC request";
                        return CopyOutcome::kBufferMismatch;
                    }
                    const auto& kbi_ptr = dst_it->second;
                    if (!kbi_ptr || kbi_ptr->blocks.size() != 1) {
                        last_error_message_ =
                            "destination block arity mismatch for cache_key=" + std::to_string(cur_key);
                        return CopyOutcome::kBufferMismatch;
                    }
                    if (has_batch_callback) {
                        batch_keys_.push_back(cur_key);
                    }
                    const CopyOutcome span_res =
                        process_span(cur_key, kbi_ptr->blocks.front(), reg_id, static_cast<uint64_t>(cur_off), len);
                    if (span_res != CopyOutcome::kOk) {
                        return span_res;
                    }
                    if (j + 1 < cnt) {
                        cur_key = static_cast<int64_t>(static_cast<__int128>(cur_key) + k_step);
                        cur_off += o_step;
                    }
                }
            }
        }
    } else {
        std::unordered_map<int64_t, const ::cuda_ipc_transfer::CudaIpcCacheKeyBlocksPB*> req_blocks;
        req_blocks.reserve(static_cast<size_t>(request_->blocks_size()));
        for (const auto& key_blocks : request_->blocks()) {
            req_blocks[key_blocks.key()] = &key_blocks;
        }

        KeyBlockInfoMap batch_blocks;
        if (has_batch_callback) {
            batch_blocks.reserve(req_blocks.size());
            for (const auto& offered : req_blocks) {
                auto target_it = all_dst_blocks.find(offered.first);
                if (target_it != all_dst_blocks.end()) {
                    batch_blocks.emplace(target_it->first, target_it->second);
                }
            }
        }
        const auto& dst_block_map = has_batch_callback ? batch_blocks : all_dst_blocks;

        if (!has_batch_callback) {
            batch_keys_.reserve(dst_block_map.size());
        }
        for (const auto& [cache_key, kbi_ptr] : dst_block_map) {
            auto it = req_blocks.find(cache_key);
            if (it == req_blocks.end()) {
                last_error_message_ = "missing cache_key=" + std::to_string(cache_key) + " in CUDA IPC request";
                return CopyOutcome::kBufferMismatch;
            }
            if (!kbi_ptr || kbi_ptr->blocks.empty()) {
                last_error_message_ = "empty destination blocks for cache_key=" + std::to_string(cache_key);
                return CopyOutcome::kBufferMismatch;
            }
            const auto& dst_infos  = kbi_ptr->blocks;
            const auto* src_key_pb = it->second;
            if (static_cast<size_t>(src_key_pb->blocks_size()) != dst_infos.size()) {
                last_error_message_ = "block vector size mismatch for cache_key=" + std::to_string(cache_key);
                return CopyOutcome::kBufferMismatch;
            }
            batch_keys_.push_back(cache_key);

            for (size_t i = 0; i < dst_infos.size(); ++i) {
                const auto&       src_span = src_key_pb->blocks(static_cast<int>(i));
                const CopyOutcome span_res = process_span(
                    cache_key, dst_infos[i], src_span.region_id(), src_span.offset_bytes(), src_span.len());
                if (span_res != CopyOutcome::kOk) {
                    return span_res;
                }
            }
        }
    }

    if (collector_) {
        collector_->block_count      = block_count;
        collector_->total_block_size = total_bytes;
    }

    // Acquire TransferTask execution slot ONLY after peer accessibility is proven,
    // so unsupported fallback leaves TransferTask intact.
    if (!startTransfer()) {
        last_error_message_ = "transfer task cancelled or already completed before execution";
        return CopyOutcome::kCancelled;
    }

    if (spans.empty()) {
        return CopyOutcome::kOk;
    }

    coalesceSpans(spans);

    std::string copy_err;
    if (!copy_fn(spans, &copy_err)) {
        last_error_message_ = copy_err.empty() ? "CUDA IPC batched peer copy failed" : copy_err;
        return CopyOutcome::kCopyFailed;
    }
    return CopyOutcome::kOk;
}

void CudaIpcTaskContext::finishFallback(::cuda_ipc_transfer::CudaIpcTransferErrorCodePB pb_code,
                                        const std::string&                              error_message) {
    // Detach task WITHOUT notifying it so fallback TCP/RDMA can match it cleanly.
    task_.reset();
    transfer_started_ = false;
    if (response_) {
        response_->set_error_code(pb_code);
        response_->set_error_message(error_message);
    }
    if (done_ != nullptr) {
        auto* closure = done_;
        done_         = nullptr;
        closure->Run();
    }
}

void CudaIpcTaskContext::run(bool success, TransferErrorCode error_code, const std::string& error_message) {
    TransferErrorCode  final_code = error_code;
    std::string        final_msg  = error_message;
    const bool         expired    = isTimeout();
    if (success && expired) {
        success    = false;
        final_code = TransferErrorCode::TIMEOUT;
        final_msg  = "CudaIpc transfer context deadline exceeded";
    }

    if (task_) {
        if (success) {
            if (task_->acceptsBatches() && !batch_keys_.empty()) {
                task_->notifyBatchDone(batch_keys_, transfer_started_);
            } else {
                task_->notifyDone(true, TransferErrorCode::OK, "", transfer_started_);
            }
        } else {
            task_->notifyDone(false, final_code, final_msg, transfer_started_);
        }
        if (task_->errorCode() != TransferErrorCode::OK) {
            success    = false;
            final_code = task_->errorCode();
            if (!task_->errorMessage().empty()) {
                final_msg = task_->errorMessage();
            }
        }
        task_.reset();
    }
    transfer_started_ = false;

    if (collector_) {
        collector_->success               = success;
        collector_->total_cost_latency_us = currentTimeUs() - start_time_us_;
        if (metrics_reporter_) {
            metrics_reporter_->report<TransferMetric, TransferServerMetricsCollector>(nullptr, collector_.get());
        }
    }

    if (response_) {
        if (success) {
            response_->set_error_code(::cuda_ipc_transfer::CUDA_IPC_TRANSFER_NONE_ERROR);
            response_->clear_error_message();
        } else {
            response_->set_error_code(toPbErrorCode(final_code));
            response_->set_error_message(final_msg);
        }
    }

    if (done_ != nullptr) {
        auto* closure = done_;
        done_         = nullptr;
        closure->Run();
    }
}

}  // namespace cuda_ipc
}  // namespace transfer
}  // namespace rtp_llm
