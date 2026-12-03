#include "rtp_llm/cpp/normal_engine/pipeline/PPExecutor.h"

#include "rtp_llm/cpp/normal_engine/pipeline/PPSerialization.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPPrefillGuardPolicy.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <utility>

#include "autil/EnvUtil.h"

#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/disaggregate/cache_store/CacheStore.h"
#include "rtp_llm/cpp/disaggregate/cache_store/PdTransferSwitches.h"
#include "rtp_llm/cpp/disaggregate/cache_store/RequestBlockBuffer.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/schedulers/PPScheduler.h"
#include "rtp_llm/cpp/utils/KVCacheUtils.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/ModelInputsLogger.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/models/Sampler.h"
#include "rtp_llm/cpp/models/eplb/ExpertBalancer.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsVerifyRunner.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpCompute.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace rtp_llm {

PPExecutor::ModelFactory PPExecutor::test_model_factory = nullptr;

namespace {

std::string head8Hex(const void* data, int64_t numel) {
    static const char* kHex = "0123456789abcdef";
    const auto*        p    = static_cast<const uint8_t*>(data);
    const auto         n    = std::min<int64_t>(numel, 8);
    std::string        out;
    out.reserve(static_cast<size_t>(n) * 2);
    for (int64_t i = 0; i < n; ++i) {
        out.push_back(kHex[p[i] >> 4]);
        out.push_back(kHex[p[i] & 0xF]);
    }
    return out;
}

int64_t intermediateCount(const torch::Tensor& mask) {
    if (!mask.defined() || mask.numel() == 0) {
        return 0;
    }
    RTP_LLM_CHECK_WITH_INFO(mask.device().is_cpu() && mask.scalar_type() == torch::kBool
                                && mask.dim() == 1 && mask.is_contiguous(),
                            "PP intermediate mask must be contiguous CPU bool [requests]");
    const auto* values = mask.data_ptr<bool>();
    return std::count(values, values + mask.numel(), true);
}

torch::Tensor finalPrefillRows(const torch::Tensor& mask) {
    intermediateCount(mask);  // Validate before host access.
    std::vector<int64_t> rows;
    const auto* values = mask.data_ptr<bool>();
    for (int64_t i = 0; i < mask.numel(); ++i) {
        if (!values[i]) {
            rows.push_back(i);
        }
    }
    return torch::tensor(rows, torch::kInt64);
}

}  // namespace

GenerateStreamPtr PPExecutor::createMinFakePrefillStream(const ModelConfig&                model_config,
                                                         const RuntimeConfig&              runtime_config,
                                                         const ResourceContext&            resource_context,
                                                         const SpeculativeExecutionConfig& sp_config,
                                                         RoleType                          role_type) {
    const auto propose_step = sp_config.type == SP_TYPE_NONE ? 0 : sp_config.gen_num_per_cycle;
    /** Entries reference block 0. PDFUSION also covers the draft proposal window;
     * a separate P stage only needs one MTP/EAGLE draft forward or a DSpARK commit. */
    const size_t reserved_blocks = role_type == RoleType::PDFUSION ? propose_step + 1 : 1;
    return makeFakeStream(1, reserved_blocks, model_config, runtime_config, resource_context);
}

GenerateStreamPtr PPExecutor::createMinFakeDecodeStream(const ModelConfig&                model_config,
                                                        const RuntimeConfig&              runtime_config,
                                                        const ResourceContext&            resource_context,
                                                        const SpeculativeExecutionConfig& sp_config) {
    const auto propose_step = sp_config.type == SP_TYPE_NONE ? 0 : sp_config.gen_num_per_cycle;
    /** Cover target verification and the next draft round, including DSpARK's
     * proposal window. All entries reference block 0 without allocating real KV blocks. */
    const size_t reserved_blocks = 2 * (propose_step + 1);
    auto         fake_stream     = makeFakeStream(1, reserved_blocks, model_config, runtime_config, resource_context);

    /** Seed [prompt, t0] with a one-token request budget. The initialization may
     * mark the request done; PP fake execution skips request sampling and dispatch. */
    StreamUpdateInfo update_info{torch::zeros({1, 1}, torch::kInt32),
                                 1,
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 false};
    fake_stream->update(update_info);

    if (sp_config.type != SP_TYPE_NONE) {
        /** PP verifies immediately; proposals stay separate from the formal history. */
        auto sp_buffer          = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buffer->propose_step = propose_step;
        sp_buffer->tokens       = torch::zeros({1, propose_step + 1}, torch::kInt32);
        fake_stream->setSPOutputBuffer(sp_buffer);
    }
    return fake_stream;
}

void PPExecutor::InflightBatch::reset() {
    skip_run      = true;
    stream_groups = StreamGroups();
    round_snapshot.clear();
    schedule_time_us = 0;
}

void PPExecutor::sendObject(const torch::Tensor& object, PPTickets& tickets) {
    auto object_size = torch::tensor({object.numel()}, torch::kInt64);
    if (obj_log_active_) {
        RTP_LLM_LOG_INFO("[PPOBJ] rank=%lld send seq=%ld obj_bytes=%lld head=%s",
                         static_cast<long long>(parallelism_config_.world_rank),
                         static_cast<long>(send_seq_),
                         static_cast<long long>(object.numel()),
                         head8Hex(object.data_ptr(), object.numel()).c_str());
    }
    send_seq_ += 2;
    tickets.push_back(transport_->asyncSend(object_size));
    tickets.push_back(transport_->asyncSend(object));
}

torch::Tensor PPExecutor::receiveObject() {
    auto object_size  = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64));
    auto size_receive = transport_->asyncReceive(object_size);
    waitTicket(*size_receive, "object size from previous stage");

    const auto nbytes         = object_size.item<int64_t>();
    auto       object         = torch::empty({nbytes}, torch::TensorOptions().dtype(torch::kUInt8));
    auto       object_receive = transport_->asyncReceive(object);
    waitTicket(*object_receive, "object payload from previous stage");
    if (obj_log_active_) {
        RTP_LLM_LOG_INFO("[PPOBJ] rank=%lld recv seq=%ld obj_bytes=%lld head=%s",
                         static_cast<long long>(parallelism_config_.world_rank),
                         static_cast<long>(recv_seq_),
                         static_cast<long long>(nbytes),
                         head8Hex(object.data_ptr(), object.numel()).c_str());
    }
    recv_seq_ += 2;
    return object;
}

void PPExecutor::asyncSendPlan(const PPExecutionPlan& plan, bool empty_plan, PPTickets& tickets) {
    sendObject(pp_serialization::serializePlan(plan, empty_plan), tickets);
}

PPExecutionPlan PPExecutor::receivePlan() {
    auto plan = pp_serialization::deserializePlan(receiveObject());
    if (plan.model_input.shutdown) {
        RTP_LLM_LOG_INFO("received pipeline shutdown sentinel from previous stage");
    }
    return plan;
}

void PPExecutor::asyncSendExecutionResult(const PPExecutionResult& result, PPTickets& tickets) {
    sendObject(pp_serialization::serializeExecutionResult(result), tickets);
}

void PPExecutor::asyncSendTensors(const PPIntermediateTensors& tensors, PPTickets& tickets) {
    sendObject(pp_serialization::serializeTensorsMetadata(tensors), tickets);
    int64_t nonempty_sends = 0;
    for (const auto& tensor_entry : tensors.tensors) {
        if (tensor_entry.second.numel() != 0) {
            if (obj_log_active_) {
                const auto& t     = tensor_entry.second;
                auto        cheap = t.flatten().slice(0, 0, std::min<int64_t>(t.numel(), 256)).to(torch::kCPU);
                int64_t     h     = 1469598103934665603LL;
                const auto* p     = static_cast<const int16_t*>(cheap.data_ptr());
                for (int64_t i = 0; i < cheap.numel() / 2; ++i) {
                    h = (h ^ static_cast<int64_t>(p[i])) * 1099511628211LL;
                }
                RTP_LLM_LOG_INFO("[PPTENS] rank=%lld send key=%s numel=%ld head_hash=%lx",
                                 static_cast<long long>(parallelism_config_.world_rank),
                                 tensor_entry.first.c_str(),
                                 static_cast<long>(t.numel()),
                                 static_cast<unsigned long>(h));
            }
            tickets.push_back(transport_->asyncSend(tensor_entry.second));
            ++nonempty_sends;
        }
    }
    if (obj_log_active_) {
        RTP_LLM_LOG_INFO("[PPTENS] rank=%lld send meta_entries=%ld nonempty=%ld",
                         static_cast<long long>(parallelism_config_.world_rank),
                         static_cast<long>(tensors.tensors.size()),
                         static_cast<long>(nonempty_sends));
    }
}

PPIntermediateTensors PPExecutor::receiveTensors(PPTickets& tickets) {
    auto tensors = pp_serialization::deserializeTensorsMetadata(receiveObject());
    if (obj_log_active_) {
        RTP_LLM_LOG_INFO("[PPTENS] rank=%lld recv meta_entries=%ld",
                         static_cast<long long>(parallelism_config_.world_rank),
                         static_cast<long>(tensors.tensors.size()));
    }
    for (auto& tensor_entry : tensors.tensors) {
        if (tensor_entry.second.numel() != 0) {
            tickets.push_back(transport_->asyncReceive(tensor_entry.second));
        }
    }
    return tensors;
}

void PPExecutor::waitTicket(PPCommTicket& ticket, const char* what, bool throw_on_timeout) {
    const bool armed = stopping_;
    if (!armed) {
        /* Running: unbounded wait, which also drives backend progress; the shutdown
         * window is re-evaluated by the next wait once data arrives. */
        try {
            ticket.wait();
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR("PP comm failed while running (peer likely died): %s", e.what());
            throw PPCommWatchdogTimeout(std::string("peer communication failed: ") + e.what());
        }
        return;
    }
    /* Stopping: bound the wait for the final frames/sentinel. Not delivering within the
     * bound means the peer is gone and this stage must exit. */
    if (ticket.wait(std::chrono::milliseconds(comm_watchdog_timeout_ms_))) {
        return;
    }
    RTP_LLM_LOG_ERROR("PP comm watchdog: %s not received within %ld ms after shutdown started%s",
                      what,
                      static_cast<long>(comm_watchdog_timeout_ms_),
                      throw_on_timeout ? "; aborting wait" : "; ignored during teardown");
    if (throw_on_timeout) {
        throw PPCommWatchdogTimeout(std::string("timed out waiting for ") + what);
    }
}

void PPExecutor::waitAll(PPTickets& tickets, const char* what, bool throw_on_timeout) {
    for (auto& ticket : tickets) {
        waitTicket(*ticket, what, throw_on_timeout);
    }
    tickets.clear();
}

void PPExecutor::publishPdPlanRequests(const PPExecutionPlan& plan, const torch::Tensor& global_input_lengths) {
    const auto& mi = plan.model_input;
    if (!mi.pd_separation || !mi.request_id.defined() || !mi.cache_keys.defined() || !mi.prefix_lengths.defined()
        || !mi.input_lengths.defined() || !mi.kv_cache_block_id.defined()) {
        return;
    }
    // With replicated CP KV every CP rank of a stage holds the same blocks; when
    // decode reads one peer per stage, only that peer needs to publish.
    if (pdPublishServingRankOnly() && parallelism_config_.tp_rank != pdServingCpRank()) {
        return;
    }
    auto cache_store = cache_manager_ ? cache_manager_->getCacheStore() : nullptr;
    if (!cache_store) {
        return;
    }
    const auto& lengths            = global_input_lengths.defined() ? global_input_lengths : mi.input_lengths;
    const auto& cache_config       = cache_manager_->cacheConfig();
    const auto  model_id           = cache_manager_->modelId();
    const auto  global_layer_begin = cache_config.global_layer_begin;
    const bool  use_mla            = cache_config.use_mla;
    const bool  use_hybrid         = cache_config.groupNums() > 1;
    const bool  use_kv_key_prefix  = use_mla || cache_config.use_opaque_kv_cache_store || use_hybrid;
    const auto& layer_group_ids    = cache_config.topology().layerGroupIdsSnapshot();
    // The plan's seq_size_per_block is not carried to every PP worker (it arrives as 1 on
    // non-root ranks of later stages), which made every chunk look final there. Use the
    // local cache config, which is identical on every rank.
    const int64_t seq_per_block = cache_config.seq_size_per_block > 0 ?
                                      static_cast<int64_t>(cache_config.seq_size_per_block) :
                                      (mi.seq_size_per_block > 0 ? mi.seq_size_per_block : 1);
    const int64_t local_layers  = cache_config.layer_num;
    const int64_t context_batch = mi.request_id.numel();

    for (int64_t i = 0; i < context_batch; ++i) {
        const bool chunk_plan = plan.pd_publish_begin.defined();
        const auto begin_token = chunk_plan ? plan.pd_publish_begin[i].item<int64_t>() : 0;
        if (begin_token < 0 || (!chunk_plan && mi.request_pd_separation.defined() && mi.request_pd_separation.numel() > i
            && !mi.request_pd_separation[i].item<bool>())) {
            continue;
        }
        const auto keys_row = mi.cache_keys[i];
        int64_t    nblocks  = 0;
        while (nblocks < keys_row.numel() && keys_row[nblocks].item<int64_t>() != 0) {
            ++nblocks;
        }
        if (nblocks == 0) {
            continue;
        }
        const int64_t prefix  = mi.prefix_lengths[i].item<int>();
        const int64_t cur_len = lengths[i].item<int>();
        if (std::getenv("RTP_LLM_PD_PUBLISH_DEBUG") != nullptr) {
            RTP_LLM_LOG_INFO("PD_PUBLISH_CHECK rank=%ld tp_rank=%ld request=%ld prefix=%ld cur_len=%ld "
                             "mi_input_len=%d nblocks=%ld seq_per_block=%ld global_defined=%d",
                             (long)parallelism_config_.world_rank,
                             (long)parallelism_config_.tp_rank,
                             (long)mi.request_id[i].item<int64_t>(),
                             (long)prefix,
                             (long)cur_len,
                             mi.input_lengths[i].item<int>(),
                             (long)nblocks,
                             (long)seq_per_block,
                             global_input_lengths.defined() ? 1 : 0);
        }
        // Only the chunk that starts the final block completes this stream's context.
        if (!chunk_plan && prefix + cur_len <= (nblocks - 1) * seq_per_block) {
            continue;
        }
        const bool intermediate = chunk_plan && plan.intermediate_chunk_mask[i].item<bool>();
        const int64_t end_block = intermediate ? std::min(nblocks, (prefix + cur_len) / seq_per_block) : nblocks;
        const int64_t request_id = mi.request_id[i].item<int64_t>();

        auto event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        event->record(cuda_graph::graphGetCurrentStream());
        auto request_block_buffer = std::make_shared<RequestBlockBuffer>(std::to_string(request_id), std::move(event));

        size_t block_count = 0;
        bool   plan_failed = false;
        for (int64_t layer_id = 0; layer_id < local_layers && !plan_failed; ++layer_id) {
            std::vector<int> layer_gids;
            if (use_hybrid) {
                if (static_cast<size_t>(layer_id) >= layer_group_ids.size() || layer_group_ids[layer_id].empty()) {
                    RTP_LLM_LOG_WARNING(
                        "publish pd plan request %ld layer %ld missing group ids", (long)request_id, (long)layer_id);
                    plan_failed = true;
                    break;
                }
                layer_gids = layer_group_ids[layer_id];
            } else {
                layer_gids.push_back(0);
            }
            for (int gid : layer_gids) {
                // The plan's block table is laid out in the PP-canonical group order, which can differ
                // from this stage's local group order (stage 1 puts swa_kv first). Index by canonical column.
                const auto&   group_desc = cache_config.topology().groupById(static_cast<size_t>(gid));
                const bool stable_full_pages = group_desc.policy.group_type == CacheGroupType::FULL
                    && group_desc.policy.active_tail_blocks == 0
                    && group_desc.seq_size_per_block == static_cast<size_t>(seq_per_block)
                    && group_desc.policy.cp_mapping == CpBlockMappingMode::NONE;
                if (intermediate && !stable_full_pages) {
                    continue;
                }
                const int64_t col        = group_desc.canonical_idx == kCanonicalIdxUnset ?
                                               static_cast<int64_t>(gid) :
                                               static_cast<int64_t>(group_desc.canonical_idx);
                if (col >= mi.kv_cache_block_id.size(0)) {
                    continue;
                }
                const auto& tag      = cache_config.tagForGroup(static_cast<size_t>(gid));
                size_t      tag_null = 0, tag_added = 0;
                const int64_t first_block = stable_full_pages ? begin_token / seq_per_block : 0;
                for (int64_t block_pos = first_block; block_pos < end_block; ++block_pos) {
                    const int block_id = mi.kv_cache_block_id[col][i][block_pos].item<int>();
                    if (isNullBlockIdx(block_id)) {
                        ++tag_null;
                        continue;
                    }
                    ++tag_added;
                    const auto cache_key = makeCacheKey(model_id,
                                                        std::to_string(keys_row[block_pos].item<int64_t>()),
                                                        global_layer_begin + layer_id,
                                                        tag);
                    auto parts = cache_manager_->convertIndexToBufferByTag(block_id, static_cast<int>(layer_id), tag);
                    const auto add_block = [&](const std::string& key, const BlockInfo& block) {
                        if (block.addr == nullptr || block.size_bytes == 0) {
                            return;
                        }
                        std::shared_ptr<void> addr(block.addr, [](void*) {});
                        request_block_buffer->addBlock(
                            key, addr, static_cast<uint32_t>(block.size_bytes), block.is_cuda, true);
                        ++block_count;
                    };
                    if (use_kv_key_prefix) {
                        if (parts.size() != 1 && parts.size() != 2) {
                            RTP_LLM_LOG_WARNING("publish pd plan request %ld unexpected parts size %zu for key %s",
                                                (long)request_id,
                                                parts.size(),
                                                cache_key.c_str());
                            plan_failed = true;
                            break;
                        }
                        add_block("kv_" + cache_key, parts[0]);
                        if (parts.size() == 2) {
                            add_block("kv_scale_" + cache_key, parts[1]);
                        }
                    } else {
                        if (parts.size() != 2 && parts.size() != 4) {
                            RTP_LLM_LOG_WARNING("publish pd plan request %ld unexpected parts size %zu for key %s",
                                                (long)request_id,
                                                parts.size(),
                                                cache_key.c_str());
                            plan_failed = true;
                            break;
                        }
                        add_block("k_" + cache_key, parts[0]);
                        add_block("v_" + cache_key, parts[1]);
                        if (parts.size() == 4) {
                            add_block("k_scale_" + cache_key, parts[2]);
                            add_block("v_scale_" + cache_key, parts[3]);
                        }
                    }
                }
                if (std::getenv("RTP_LLM_PD_PUBLISH_DEBUG") != nullptr
                    && global_layer_begin + layer_id + 1 == static_cast<int64_t>(global_layer_begin + local_layers)) {
                    std::string present;
                    for (int64_t bp = 0; bp < nblocks; ++bp) {
                        if (!isNullBlockIdx(mi.kv_cache_block_id[col][i][bp].item<int>())) {
                            present += std::to_string(bp) + ",";
                        }
                    }
                    RTP_LLM_LOG_INFO("PD_PUBLISH_TAG rank=%ld layer=%ld tag=%s added=%zu null=%zu nblocks=%ld "
                                     "present_pos=%s",
                                     (long)parallelism_config_.world_rank,
                                     (long)(global_layer_begin + layer_id),
                                     tag.c_str(),
                                     tag_added,
                                     tag_null,
                                     (long)nblocks,
                                     present.substr(0, 200).c_str());
                }
                if (plan_failed) {
                    break;
                }
            }
        }
        if (plan_failed || block_count == 0) {
            continue;
        }
        RTP_LLM_LOG_INFO("publish pd plan kv cache, request %ld, rank %ld, model_id %zu, blocks %zu",
                         (long)request_id,
                         (long)parallelism_config_.world_rank,
                         model_id,
                         block_count);
        cache_store->store(request_block_buffer, [request_id, block_count](bool success, CacheStoreErrorCode ec) {
            if (!success) {
                RTP_LLM_LOG_WARNING("publish pd plan kv cache store failed, request %ld, error %s",
                                    (long)request_id,
                                    CacheStoreErrorCodeToString(ec).c_str());
                return;
            }
            RTP_LLM_LOG_INFO(
                "publish pd plan kv cache store done, request %ld, blocks %zu", (long)request_id, block_count);
        });
    }
}

absl::Status PPExecutor::processExecutionResult(InflightBatch& batch) {
    /** Fake batches still complete the PP round trip before their result is discarded. */
    auto result = pp_serialization::deserializeExecutionResult(receiveObject());
    if (batch.stream_groups.isFakeStream()) {
        RTP_LLM_LOG_DEBUG("PP fake batch completed: dp_rank=%ld", parallelism_config_.dp_rank);
        return absl::OkStatus();
    }
    const auto dispatch_begin_us = pp_step_log_ ? autil::TimeUtility::currentTimeInMicroSeconds() : 0;
    auto status = batch_stream_processor_->dispatchExecutionResult(batch.stream_groups, result, batch.round_snapshot);
    if (pp_step_log_) {
        RTP_LLM_LOG_INFO("[PPHANDOFF] rank=%lld streams=%ld dispatch_us=%ld",
                         static_cast<long long>(parallelism_config_.world_rank),
                         static_cast<long>(batch.stream_groups.allStreams().size()),
                         static_cast<long>(autil::TimeUtility::currentTimeInMicroSeconds() - dispatch_begin_us));
    }
    return status;
}

PPExecutor::PPExecutor(const EngineInitParams&                params,
                       const std::shared_ptr<KVCacheManager>& cache_manager,
                       bool                                   warm_up,
                       MlaOpsType                             mla_ops_type,
                       std::function<void()>                  profile_step_start,
                       std::function<void()>                  profile_step_finish,
                       ProposeModelEngineInitParams*          propose_params):
    Executor(),
    warm_up_(warm_up),
    role_type_(params.pd_sep_config.role_type),
    cache_manager_(cache_manager),
    sp_enabled_(params.sp_config.type != SP_TYPE_NONE),
    is_dspark_(params.sp_config.type == SP_TYPE_DSPARK),
    chunked_prefill_enabled_(PPScheduler::supportsChunkedPrefill(
        params.runtime_config, params.pd_sep_config, params.parallelism_config, params.sp_config)),
    dspark_mask_token_id_(static_cast<int32_t>(params.sp_config.sp_dspark_mask_token_id)),
    propose_step_(params.sp_config.gen_num_per_cycle),
    position_id_len_factor_(params.model_config_.attn_config.rope_config.index_factor),
    parallelism_config_(params.parallelism_config),
    pp_layout_(RankLayout::fromParallelismConfig(parallelism_config_)),
    slots_(parallelism_config_.pp_size + 1),
    profile_step_start_(std::move(profile_step_start)),
    profile_step_finish_(std::move(profile_step_finish)),
    metrics_reporter_(params.metrics_reporter),
    tps_reporter_(MetricsLoopReporter<RtpLLMTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        isFirstStage() && isStageRoot() && !warm_up_ ? metrics_reporter_ : nullptr)),
    wall_tps_reporter_(WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        isFirstStage() && isStageRoot() && !warm_up_ ? metrics_reporter_ : nullptr)) {
    const char* stream_async = std::getenv("RTP_LLM_STREAM_ASYNC");
    RTP_LLM_CHECK_WITH_INFO(stream_async == nullptr || std::strcmp(stream_async, "1") != 0,
                            "pipeline parallelism does not support async runner (RTP_LLM_STREAM_ASYNC)");
    RTP_LLM_CHECK_WITH_INFO(params.sp_config.type == SP_TYPE_NONE || params.sp_config.type == SP_TYPE_MTP
                                || params.sp_config.type == SP_TYPE_EAGLE || params.sp_config.type == SP_TYPE_DSPARK,
                            "pipeline parallelism only supports MTP, EAGLE and DSpARK speculative decoding");
    RTP_LLM_CHECK_WITH_INFO(!params.ffn_disaggregate_config.enable_ffn_disaggregate,
                            "pipeline parallelism does not support FFN disaggregation");
    RTP_LLM_CHECK_WITH_INFO(!parallelism_config_.enable_sp && parallelism_config_.ffn_sp_size == 1,
                            "pipeline parallelism does not support sequence parallelism");
    RTP_LLM_CHECK_WITH_INFO(!parallelism_config_.use_ub_comm,
                            "pipeline parallelism does not support user-buffer communication");
    RTP_LLM_CHECK_WITH_INFO(role_type_ == RoleType::PDFUSION || role_type_ == RoleType::PREFILL
                                || role_type_ == RoleType::DECODE,
                            "pipeline parallelism requires the PDFUSION, PREFILL, or DECODE role");
    // Active CP is a P-side execution mode. D-side PREFILL_CP only describes
    // imported KV; PDFUSION would also send verify/decode through this model.
    RTP_LLM_CHECK_WITH_INFO(!parallelism_config_.prefill_cp_config.is_enabled() || role_type_ == RoleType::PREFILL,
                            "PP context parallel execution requires the PREFILL role; "
                            "DECODE imports CP KV with cp_rotate_method=PREFILL_CP");
    RTP_LLM_CHECK_WITH_INFO(!params.runtime_config.use_batch_decode_scheduler,
                            "pipeline parallelism does not support BatchDecodeScheduler");
    const char* device_input = std::getenv("RTP_LLM_DEVICE_INPUT");
    RTP_LLM_CHECK_WITH_INFO(device_input == nullptr || std::strcmp(device_input, "1") != 0,
                            "pipeline parallelism does not support device-input mode (RTP_LLM_DEVICE_INPUT)");

    if (const char* watchdog_timeout_env = std::getenv("RTP_LLM_PP_COMM_WATCHDOG_TIMEOUT_MS")) {
        comm_watchdog_timeout_ms_ = std::max<int64_t>(1, std::strtoll(watchdog_timeout_env, nullptr, 10));
    }

    RTP_LLM_CHECK_WITH_INFO(!sp_enabled_ || params.sp_config.gen_num_per_cycle > 0,
                            "PP speculative decoding requires a positive gen_num_per_cycle, got %ld",
                            params.sp_config.gen_num_per_cycle);
    RTP_LLM_CHECK_WITH_INFO(!is_dspark_ || dspark_mask_token_id_ >= 0,
                            "PP DSpARK requires sp_dspark_mask_token_id, got %d",
                            dspark_mask_token_id_);
    RTP_LLM_CHECK_WITH_INFO(!parallelism_config_.dsv4_dspark_prefill_compat
                                || (is_dspark_ && role_type_ == RoleType::PREFILL
                                    && parallelism_config_.dsv4_dspark_prefill_profile_valid()),
                            "resolved DSpARK CEP2PP2/CEP4PP2 capability requires the PREFILL DSpARK executor");
    // forwardMicroBatched bypasses the CP input/output processing in forward().
    RTP_LLM_CHECK_WITH_INFO((!is_dspark_ && !parallelism_config_.local_cp_enabled())
                                || params.device_resource_config.enable_layer_micro_batch == 0,
                            "PP CP and DSpARK do not support layer micro-batching");

    if (!warm_up_) {
        transport_ = std::make_unique<TorchDistributedPPTransport>(pp_layout_.prevRank(), pp_layout_.nextRank());
    }

    enable_detail_log_ = params.profiling_debug_logging_config.enable_detail_log;
    RTP_LLM_LOG_INFO("enable_detail_log_ = %d, tp_rank_ = %d", enable_detail_log_, parallelism_config_.tp_rank);
    round_device_sync_ = autil::EnvUtil::getEnv<int64_t>("RTP_LLM_PP_ROUND_DEVICE_SYNC", static_cast<int64_t>(1)) != 0;
    round_fwd_event_sync_ =
        autil::EnvUtil::getEnv<int64_t>("RTP_LLM_PP_ROUND_FWD_EVENT_SYNC", static_cast<int64_t>(1)) != 0;
    RTP_LLM_LOG_INFO("PPExecutor per-round sync: device_sync=%d fwd_event_sync=%d "
                     "(RTP_LLM_PP_ROUND_DEVICE_SYNC / RTP_LLM_PP_ROUND_FWD_EVENT_SYNC)",
                     static_cast<int>(round_device_sync_),
                     static_cast<int>(round_fwd_event_sync_));
    // Sender and receiver diagnostics must be enabled together; default off.
    pp_step_log_ = autil::EnvUtil::getEnv("RTP_LLM_PP_OBJ_LOG", false);
    if (params.profiling_debug_logging_config.enable_model_inputs_log) {
        model_inputs_logger_ =
            std::make_shared<ModelInputsLogger>(params.parallelism_config.world_rank,
                                                params.profiling_debug_logging_config.log_file_backup_count,
                                                metrics_reporter_);
    }

    if (params.eplb_config.enable_eplb() && params.model_config_.moe_style != 0) {
        const auto first_moe_layer =
            pp_layout_.firstMoeLayer(params.model_config_.num_layers, params.model_config_.moe_layer_index);
        if (first_moe_layer >= 0) {
            const auto& moe_kernel = params.gpt_weights.layers[first_moe_layer].ffn_weights.moe_gate_weight->kernel;
            auto        moe_weight_type     = torchDTypeToDataType(moe_kernel.dtype());
            bool        is_gated_activation = params.model_config_.isGatedActivation();
            auto        moe_inter_size      = is_gated_activation ? moe_kernel.size(1) / 2 : moe_kernel.size(1);

            expert_balancer_ =
                std::make_shared<ExpertBalancer>(params.model_config_.expert_num,
                                                 params.eplb_config.phy_exp_num(params.model_config_.expert_num),
                                                 params.model_config_.num_layers,
                                                 moe_inter_size,
                                                 params.model_config_.hidden_size,
                                                 params.parallelism_config,
                                                 pp_layout_.myLayerRange(params.model_config_.num_layers),
                                                 params.py_eplb,
                                                 moe_weight_type,
                                                 params.model_config_.quant_algo,
                                                 metrics_reporter_,
                                                 params.eplb_config);
        }
    }

    if (!warm_up_ && isLastStage() && isStageRoot()) {
        const auto initial_sampler_batch_size =
            static_cast<size_t>(std::max<int64_t>(1, params.runtime_config.max_generate_batch_size));
        sampler_ = std::make_unique<Sampler>(SamplerInitParams{initial_sampler_batch_size, false});
    }

    const size_t runtime_tokens_per_block        = cache_manager_ ? cache_manager_->cacheConfig().seq_size_per_block :
                                                                    params.model_config_.attn_config.tokens_per_block;
    const size_t runtime_kernel_tokens_per_block = cache_manager_ ?
                                                       cache_manager_->cacheConfig().kernel_seq_size_per_block :
                                                       params.model_config_.attn_config.kernel_tokens_per_block;

    GptModelInitParams model_init_params(
        {params.gpt_weights,
         genModelDescription(params.model_config_, params.parallelism_config, params.eplb_config, params.moe_config),
         cache_manager_ ? std::make_optional(cache_manager_->getMainModelGroupedCacheLayerLayout()) : std::nullopt,
         params.model_id,
         params.parallelism_config,
         params.hw_kernel_config,
         params.profiling_debug_logging_config,
         params.runtime_config,
         params.concurrency_config,
         params.sp_config,
         params.device_resource_config,
         mla_ops_type,
         params.model_config_.max_seq_len,
         params.model_config_.hidden_size,
         runtime_tokens_per_block,
         runtime_kernel_tokens_per_block,
         cache_manager_,
         std::nullopt,
         params.model_config_.hc_mult});

    if (!params.py_model.is_none()) {
        RTP_LLM_LOG_INFO("init executor with python model");
        model_ = std::make_unique<PyWrappedModel>(
            model_init_params, params.py_model, false, sp_enabled_ && isLastStage() && !warm_up_);
    } else if (test_model_factory) {
        RTP_LLM_LOG_INFO("init executor with test model factory");
        model_ = test_model_factory(model_init_params);
    } else {
        RTP_LLM_LOG_WARNING("py_model is None — model will not be initialized (test mode)");
    }

    if (propose_params && propose_params->draftModel() && !warm_up_) {
        for (auto& draft_params : *propose_params->mtp_model_params_) {
            if (is_dspark_) {
                RTP_LLM_CHECK_WITH_INFO(draft_params->model_config_.vocab_size == params.model_config_.vocab_size,
                                        "PP DSpARK requires identical draft/target vocabularies, got %ld and %ld",
                                        draft_params->model_config_.vocab_size,
                                        params.model_config_.vocab_size);
            }
            std::optional<GroupedCacheLayerLayout> draft_cache_layer_layout;
            size_t draft_tokens_per_block        = draft_params->model_config_.attn_config.tokens_per_block;
            size_t draft_kernel_tokens_per_block = draft_params->model_config_.attn_config.kernel_tokens_per_block;
            if (cache_manager_) {
                draft_cache_layer_layout       = cache_manager_->getMTPModuleGroupedCacheLayerLayout(0);
                const auto& draft_cache_config = *cache_manager_->cacheConfig().mtp_sub_configs[0];
                draft_tokens_per_block         = draft_cache_config.seq_size_per_block;
                draft_kernel_tokens_per_block  = draft_cache_config.kernel_seq_size_per_block;
            }

            GptModelInitParams draft_init_params({draft_params->gpt_weights,
                                                  genModelDescription(draft_params->model_config_,
                                                                      draft_params->parallelism_config,
                                                                      draft_params->eplb_config,
                                                                      draft_params->moe_config),
                                                  draft_cache_layer_layout,
                                                  draft_params->model_id,
                                                  draft_params->parallelism_config,
                                                  params.hw_kernel_config,
                                                  params.profiling_debug_logging_config,
                                                  params.runtime_config,
                                                  params.concurrency_config,
                                                  params.sp_config,
                                                  params.device_resource_config,
                                                  mla_ops_type,
                                                  draft_params->model_config_.max_seq_len,
                                                  draft_params->model_config_.hidden_size,
                                                  draft_tokens_per_block,
                                                  draft_kernel_tokens_per_block,
                                                  cache_manager_,
                                                  std::make_optional(0),
                                                  draft_params->model_config_.hc_mult});

            if (!params.py_sp_model.is_none()) {
                RTP_LLM_LOG_INFO("init PP executor with python draft model");
                draft_model_ =
                    std::make_unique<PyWrappedModel>(draft_init_params,
                                                     params.py_sp_model,
                                                     false,
                                                     false,
                                                     is_dspark_,
                                                     is_dspark_ ? DSparkCallPhase::COMMIT : DSparkCallPhase::NONE);
            } else if (test_model_factory) {
                draft_model_ = test_model_factory(draft_init_params);
            } else {
                RTP_LLM_LOG_WARNING("py_sp_model is None — draft model will not be initialized (test mode)");
            }
            /** Runtime uses active module 0. */
            break;
        }
        if (isStageRoot()) {
            const auto& draft_weights = propose_params->getEngineInitParams().gpt_weights;
            const auto& d2t_map       = draft_model_ ? draft_model_->weights_.d2t_map : draft_weights.d2t_map;
            if (!is_dspark_) {
                fast_topk_sampler_ = std::make_unique<speculative::FastTopKSampler>(d2t_map);
            }
            speculative_sampler_       = std::make_unique<speculative::SpeculativeSampler>(d2t_map, propose_step_);
            spec_logits_verify_runner_ = std::make_unique<SpecLogitsVerifyRunner>();
        }
    }

    const auto& cache_config = cache_manager_ ? cache_manager_->cacheConfig() : CacheConfig();
    batch_stream_processor_  = std::make_unique<PPBatchStreamProcessor>(params.model_config_,
                                                                       params.pd_sep_config,
                                                                       params.profiling_debug_logging_config,
                                                                       cache_config,
                                                                       warm_up_,
                                                                       params.sp_config.type);
    LogitsProcessorFactory::init(params.model_config_, params.grammar_config, params.sp_config.tree_decode_config);
    cudaProfilerBegin();
}

PPExecutor::~PPExecutor() {
    for (auto& slot : slots_) {
        waitAll(slot.plan_sends, "plan send completion", false);
        waitAll(slot.activation_sends, "activation send completion", false);
        waitAll(slot.execution_result_sends, "execution result send completion", false);
    }
    cudaProfilerEnd();
}

void PPExecutor::releaseAllModelBuffers() {
    buffer_holder_.release();
    // model_ is unset in test mode (py_model is None); nothing to release then.
    if (model_) {
        model_->releaseBuffers();
    }
    if (draft_model_) {
        draft_model_->releaseBuffers();
    }
}

absl::Status PPExecutor::warmUp(const ScheduleOutput& schedule_output) {
    RTP_LLM_CHECK_WITH_INFO(model_ != nullptr, "model is not initialized for PP warmup");

    StreamGroups stream_groups(schedule_output.streams);
    auto         model_input_status = batch_stream_processor_->gatherModelInput(stream_groups, buffer_holder_);
    RETURN_IF_STATUS_OR_ERROR(model_input_status);
    auto model_input = std::move(model_input_status.value());

    /* Each stage warms up the same fake request locally and only requires TP synchronization. */
    tpSyncModelInputs(model_input, parallelism_config_);

    releaseAllModelBuffers();
    if (cache_manager_) {
        cache_manager_->zeroBlocks(model_input.kv_cache_blocks_to_zero);
        model_input.kv_cache_blocks_to_zero = torch::Tensor();
        if (model_input.kv_cache_update_mapping.defined()) {
            cache_manager_->blockBatchCopy(model_input.kv_cache_update_mapping);
        }
    }

    PPIntermediateTensors input_tensors;
    PPIntermediateTensors output_tensors;
    if (!isFirstStage()) {
        input_tensors = model_->makePPWarmUpInputTensors(model_input, parallelism_config_.local_cp_enabled());
    }

    (void)model_->forwardPP(
        model_input, isFirstStage() ? nullptr : &input_tensors, isLastStage() ? nullptr : &output_tensors);
    if (expert_balancer_) {
        RtpLLMExecutorMetricsCollector collector;
        expert_balancer_->stepForward(*model_, collector);
    }

    /* Keep model tensors alive until lazy initialization kernels finish. */
    cudaSyncAndCheck();
    releaseAllModelBuffers();
    return absl::OkStatus();
}

void PPExecutor::prepareStreams(std::list<GenerateStreamPtr>& streams) {
    // PREFILL servers can also receive requests that bypass PD. Exempt only
    // streams marked as real PD, using the same predicate as the policy tests.
    if (parallelism_config_.dsv4_prefill_cp_compat) {
        for (auto it = streams.begin(); it != streams.end();) {
            const auto& stream = *it;
            if (dsv4PrefillCpGuardRejects(parallelism_config_.dsv4_prefill_cp_compat,
                                          parallelism_config_.role_type,
                                          stream->queryPdSep(),
                                          stream->isFakeStream(),
                                          stream->isPerfTest(),
                                          stream->generateConfig()->max_new_tokens)) {
                stream->reportError(ErrorCode::INVALID_PARAMS,
                                    "DSV4 PP PREFILL_CP compatibility supports one-token prefill requests only");
                if (chunked_prefill_enabled_ && stream->enableFastGen() && stream->isContextStream()
                    && !stream->isFakeStream()) {
                    stream->ppResultReturned();
                }
                stream->clearPPInflight();
                it = streams.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (!sp_enabled_) {
        return;
    }

    const auto token_count = static_cast<int64_t>(propose_step_ + 1);
    for (auto it = streams.begin(); it != streams.end();) {
        const auto& stream = *it;
        auto        error  = LogitsProcessorFactory::validateMtpCompatibility(stream->getAllLogitsProcessorPtr());
        if (error.has_value()) {
            stream->reportError(error->code(), error->ToString());
            // The scheduler marked this request in flight, but no plan will carry it.
            if (chunked_prefill_enabled_ && stream->enableFastGen() && stream->isContextStream()
                && !stream->isFakeStream()) {
                stream->ppResultReturned();
            }
            stream->clearPPInflight();
            it = streams.erase(it);
            continue;
        }
        auto       sp_output_buffer = stream->getSPOutputBuffer();
        const bool is_fake_stream   = stream->isFakeStream() || stream->isPerfTest();
        if (!sp_output_buffer) {
            RTP_LLM_CHECK_WITH_INFO(stream->isContextStream() || is_fake_stream,
                                    "PP speculative decode requires proposal tokens, request_id=%ld",
                                    stream->streamId());
            sp_output_buffer         = std::make_shared<SpeculativeExecutorStreamOutput>();
            sp_output_buffer->tokens = torch::zeros({1, token_count}, torch::kInt32);
            stream->setSPOutputBuffer(sp_output_buffer);
        } else if (is_fake_stream
                   && (!sp_output_buffer->tokens.defined() || sp_output_buffer->tokens.numel() != token_count)) {
            sp_output_buffer->tokens = torch::zeros({1, token_count}, torch::kInt32);
        }
        RTP_LLM_CHECK_WITH_INFO(
            sp_output_buffer->tokens.defined() && sp_output_buffer->tokens.device().is_cpu()
                && sp_output_buffer->tokens.scalar_type() == torch::kInt32 && sp_output_buffer->tokens.is_contiguous()
                && sp_output_buffer->tokens.numel() == token_count,
            "PP speculative token buffer must contain one target token and %zu draft tokens, request_id=%ld",
            propose_step_,
            stream->streamId());
        sp_output_buffer->propose_step = propose_step_;
        ++it;
    }
}

absl::StatusOr<PPExecutionPlan> PPExecutor::buildPlan(const StreamGroups&         stream_groups,
                                                      const std::vector<int64_t>& finished_request_ids) {
    RTP_LLM_CHECK_WITH_INFO(isFirstStage(), "only the first PP stage can build an execution plan from streams");

    PPExecutionPlan plan;
    plan.finished_request_ids = finished_request_ids;

    const auto streams     = stream_groups.allStreams();
    plan.is_decode         = !streams.empty() && !streams.front()->isContextStream();
    const bool need_verify = sp_enabled_ && plan.is_decode;

    auto model_input_status =
        need_verify ?
            batch_stream_processor_->gatherTargetVerifyModelInput(stream_groups, propose_step_, buffer_holder_) :
            batch_stream_processor_->gatherModelInput(stream_groups, buffer_holder_);
    RETURN_IF_STATUS_OR_ERROR(model_input_status);
    plan.model_input          = std::move(model_input_status.value());
    plan.model_input.skip_run = stream_groups.empty();

    if ((is_dspark_ || (sp_enabled_ && role_type_ == RoleType::PREFILL)) && chunked_prefill_enabled_
        && !plan.is_decode && !stream_groups.empty() && !plan.model_input.is_fake_stream) {
        RTP_LLM_CHECK_WITH_INFO(!is_dspark_ || streams.size() == 1,
                                "DSpARK chunked prefill requires one request per CP batch");
        RTP_LLM_CHECK_WITH_INFO(stream_groups.totalModelBatchSize() == streams.size(),
                                "speculative chunked prefill requires one sequence per request");
        plan.intermediate_chunk_mask = torch::empty({static_cast<int64_t>(streams.size())},
                                                    torch::TensorOptions(torch::kBool).pinned_memory(true));
        int64_t row = 0;
        plan.pd_publish_begin = torch::empty({static_cast<int64_t>(streams.size())}, torch::kInt64);
        for (const auto& stream : streams) {
            // The first chunk also serves a locally reused prefix to a cold Decode.
            const auto prefix = stream->prefixLength();
            plan.pd_publish_begin.data_ptr<int64_t>()[row] =
                stream->queryPdSep() ? (prefix == stream->reuseLength() ? 0 : prefix) : -1;
            plan.intermediate_chunk_mask.data_ptr<bool>()[row++] = stream->isChunkStream();
        }
        // Only final rows may register persistent target/draft state for PD.
        plan.model_input.request_pd_separation.masked_fill_(plan.intermediate_chunk_mask, false);
        if (!is_dspark_ && intermediateCount(plan.intermediate_chunk_mask) > 0) {
            RTP_LLM_CHECK_WITH_INFO(!plan.model_input.need_all_logits,
                                    "MTP chunked prefill does not support full prompt logits/loss");
            auto rows = finalPrefillRows(plan.intermediate_chunk_mask);
            auto indexes = plan.model_input.lm_output_indexes.index_select(
                0, rows.to(plan.model_input.lm_output_indexes.device()));
            plan.model_input.lm_output_indexes = indexes.is_cuda() ? indexes : indexes.pin_memory();
        }
    }

    static const bool kLogWindow = std::getenv("RTP_LLM_LOG_TPSYNC") != nullptr;
    if (kLogWindow && !plan.model_input.skip_run) {
        const auto& s = *(stream_groups.allStreams().front());
        RTP_LLM_LOG_INFO("[WINDOW] rank=%lld req=%ld tokens=%ld input_len=%d prefix=%d ctx=%d chunk_cur=%d chunking=%d",
                         static_cast<long long>(parallelism_config_.world_rank),
                         s.streamId(),
                         plan.model_input.combo_tokens.size(0),
                         s.inputLength(),
                         s.prefixLength(),
                         s.contextLength(),
                         s.currentChunkLen(),
                         s.isChunkStream() ? 1 : 0);
    }

    if (!plan.model_input.skip_run) {
        plan.sampling_plan = batch_stream_processor_->gatherSamplingPlan(stream_groups);
        plan.output_config = batch_stream_processor_->gatherOutputConfig(stream_groups);
        plan.draft_next_position_ids =
            batch_stream_processor_->gatherDraftNextPositionIds(stream_groups, plan.model_input);
        if (intermediateCount(plan.intermediate_chunk_mask) > 0 && !is_dspark_) {
            plan.draft_next_token_ids = batch_stream_processor_->gatherDraftNextTokenIds(stream_groups);
        }
    }

    return plan;
}

void PPExecutor::advanceSamplingStates(const PPSamplingPlan& sampling_plan, PPExecutionResult& result) {
    const auto stream_count = sampling_plan.request_ids.size(0);

    const auto* request_ids      = sampling_plan.request_ids.data_ptr<int64_t>();
    const auto* input_lengths    = sampling_plan.input_lengths.data_ptr<int32_t>();
    const auto* sequence_lengths = sampling_plan.sequence_lengths.data_ptr<int32_t>();
    const auto& cum_log_probs    = result.cum_log_probs;
    int64_t     batch_idx        = 0;
    for (int64_t stream_idx = 0; stream_idx < stream_count; ++stream_idx) {
        const int64_t stream_batch_size = std::max<int32_t>(sampling_plan.num_return_sequences[stream_idx], 1);

        if (result.request_errors[stream_idx].hasError()
            || (result.new_token_lengths.defined()
                && result.new_token_lengths.data_ptr<int32_t>()[batch_idx] == 0)) {
            batch_idx += stream_batch_size;
            continue;
        }
        auto& state = sampling_states_.at(request_ids[stream_idx]);

        std::optional<ErrorInfo> error;
        const auto               num_new_tokens =
            result.new_token_lengths.defined() ? result.new_token_lengths.data_ptr<int32_t>()[batch_idx] : 1;
        const auto new_tokens =
            result.new_token_ids.narrow(0, batch_idx, stream_batch_size).narrow(1, 0, num_new_tokens);
        for (const auto& processor : state.logits_processors) {
            error = processor->updateStatus(new_tokens, num_new_tokens);
            if (error.has_value()) {
                break;
            }
        }
        const int64_t expected_output_len = sequence_lengths[batch_idx] - input_lengths[batch_idx] + num_new_tokens;
        if (!error.has_value()) {
            for (size_t processor_index = 0; processor_index < state.logits_processors.size(); ++processor_index) {
                const auto processor_output_len = state.logits_processors[processor_index]->committedOutputLen();
                if (processor_output_len.has_value() && processor_output_len.value() != expected_output_len) {
                    error = ErrorInfo(ErrorCode::UNKNOWN_ERROR,
                                      "logits processor committed output length mismatch: processor_index="
                                          + std::to_string(processor_index)
                                          + ", processor=" + std::to_string(processor_output_len.value())
                                          + ", expected=" + std::to_string(expected_output_len));
                    break;
                }
            }
        }
        if (error.has_value()) {
            result.request_errors[stream_idx] = std::move(error.value());
        } else if (cum_log_probs.defined()) {
            state.cum_log_probs.copy_(cum_log_probs.narrow(0, batch_idx, stream_batch_size));
        }
        batch_idx += stream_batch_size;
    }
}

void PPExecutor::clipNewTokenLengths(const PPSamplingPlan& sampling_plan, PPExecutionResult& result) const {
    const auto  count            = sampling_plan.request_ids.numel();
    auto*       lengths          = result.new_token_lengths.data_ptr<int32_t>();
    const auto* max_tokens       = sampling_plan.max_tokens.data_ptr<int32_t>();
    const auto* sequence_lengths = sampling_plan.sequence_lengths.data_ptr<int32_t>();
    for (int64_t row = 0; row < count; ++row) {
        lengths[row] = std::min(lengths[row], max_tokens[row] - sequence_lengths[row]);
    }
}

void PPExecutor::verifyDraftTokens(const PPExecutionPlan& plan,
                                   const torch::Tensor&   target_logits,
                                   PPExecutionResult&     result) {
    const auto     batch_size         = plan.sampling_plan.request_ids.size(0);
    const auto     verify_token_count = static_cast<int64_t>(propose_step_ + 1);
    const auto     vocab_size         = target_logits.size(1);
    PPOutputConfig output_config;
    output_config.return_all_probs = ReturnAllProbsMode::DEFAULT;
    auto inputs                    = batch_stream_processor_->gatherSamplerInputs(plan.sampling_plan,
                                                               output_config,
                                                               target_logits,
                                                               sampling_states_,
                                                               true,
                                                               propose_step_,
                                                               plan.model_input.combo_tokens);
    inputs.logits_processor_states_ptr.reset();

    SamplerOutput draft_sampler_output;
    draft_sampler_output.token_ids = plan.model_input.combo_tokens.reshape({batch_size, verify_token_count})
                                         .narrow(1, 1, propose_step_)
                                         .contiguous();
    /** Draft argmax and fixed PD padding both define point-mass proposals. */
    draft_sampler_output.token_ids_are_point_mass = true;
    SpecLogitsVerifyRunner::LaunchTask task;
    task.total_streams = batch_size;
    task.propose_step  = propose_step_;
    task.vocab_size    = vocab_size;
    task.draft_tokens  = draft_sampler_output.token_ids;
    speculative::SpeculativeSamplingParams params;
    params.do_sample    = plan.sampling_plan.spec_do_sample;
    params.force_accept = plan.sampling_plan.force_sp_accept;
    params.generators.reserve(batch_size);
    const auto* request_ids = plan.sampling_plan.request_ids.data_ptr<int64_t>();
    for (int64_t row = 0; row < batch_size; ++row) {
        const auto& state = sampling_states_.at(request_ids[row]);
        params.generators.push_back(state.generator);
        for (const auto& processor : state.logits_processors) {
            const auto capability = processor->mtpCapability();
            if (capability.mode == MtpProcessorMode::SPEC_VERIFY) {
                task.active.push_back({processor, static_cast<size_t>(row)});
            }
        }
    }
    SpecLogitsVerifyRunner::LaunchResult verify_result;
    if (!task.active.empty()) {
        verify_result = spec_logits_verify_runner_->run(task);
        if (verify_result.ready_event) {
            verify_result.ready_event->block(cuda_graph::graphGetCurrentStream());
        }
        SpecLogitsVerifyRunner::applyMaskToLogits(inputs.logits, verify_result, vocab_size);
    }

    auto target_sampler_output = sampler_->forward(inputs);
    target_sampler_output.all_probs =
        target_sampler_output.all_probs.reshape({batch_size, verify_token_count, vocab_size});
    speculative::SpeculativeSamplerOutput accepted;
    mtp::runRejectionSampling(
        *speculative_sampler_, params, draft_sampler_output, target_sampler_output, verify_result, accepted);
    auto host_accepted           = mtp::getHostAcceptedTokens(accepted);
    result.new_token_ids         = std::move(host_accepted.token_ids);
    result.new_token_lengths     = std::move(host_accepted.lengths);
    const auto  verify_success   = target_sampler_output.success.to(torch::kCPU).contiguous();
    const auto* max_tokens       = plan.sampling_plan.max_tokens.data_ptr<int32_t>();
    const auto* sequence_lengths = plan.sampling_plan.sequence_lengths.data_ptr<int32_t>();
    for (int64_t row = 0; row < batch_size; ++row) {
        auto& error = result.request_errors[row];
        if (error.hasError()) {
            continue;
        }
        if (static_cast<size_t>(row) < accepted.processor_errors.size() && accepted.processor_errors[row].has_value()) {
            error = std::move(accepted.processor_errors[row].value());
            continue;
        }
        // Suffix rows beyond the accepted prefix (or length cap) are not consumed.
        // A sampler failure there must not turn an earlier valid rejection into a request error.
        const auto used_rows =
            std::min(result.new_token_lengths.data_ptr<int32_t>()[row], max_tokens[row] - sequence_lengths[row]);
        for (int64_t step = 0; step < used_rows; ++step) {
            const auto index = row * verify_token_count + step;
            if (!verify_success.data_ptr<bool>()[index]) {
                error = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "sampler generate token id failed");
                break;
            }
        }
    }
}

void PPExecutor::prepareDraftPrefillAfterTargetPrefill(GptModelInputs&      draft_prefill_input,
                                                       const torch::Tensor& target_hidden_states,
                                                       const torch::Tensor& sampled_token_ids,
                                                       const torch::Tensor& next_position_ids) {
    mtp::prepareDraftPrefillAfterTargetPrefill(draft_prefill_input,
                                               target_hidden_states,
                                               sampled_token_ids,
                                               next_position_ids,
                                               position_id_len_factor_,
                                               buffer_holder_);
}

void PPExecutor::prepareDraftPrefillAfterVerify(GptModelInputs&      draft_prefill_input,
                                                const torch::Tensor& target_hidden_states,
                                                const torch::Tensor& accepted_token_ids,
                                                const torch::Tensor& accepted_lengths) {
    mtp::prepareDraftPrefillAfterVerify(draft_prefill_input,
                                        target_hidden_states,
                                        accepted_token_ids,
                                        accepted_lengths,
                                        draft_input_layout_,
                                        position_id_len_factor_,
                                        buffer_holder_);
}

void PPExecutor::broadcastPostRejectionInputs(GptModelInputs& draft_input) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_post_rejection)");

    if (parallelism_config_.tp_size > 1) {
        mtp::syncDraftPrefillAfterVerify(draft_input, draft_input_layout_, parallelism_config_);
    }
}

GptModelOutputs PPExecutor::forwardDraftModel(GptModelInputs& draft_input) {
    if (cache_manager_) {
        const auto& draft_cache_config    = cache_manager_->getMTPModuleCacheConfig(0);
        draft_input.kv_block_stride_bytes = draft_cache_config.kv_block_stride_bytes;
        draft_input.kv_scale_stride_bytes = draft_cache_config.kv_scale_stride_bytes;
    }
    if (model_inputs_logger_) {
        model_inputs_logger_->log(draft_input, ModelInputsModelRole::DRAFT, draft_model_->model_id_);
    }
    return draft_model_->forward(draft_input);
}

void PPExecutor::prepareDSparkCommitInput(GptModelInputs& commit_input, const torch::Tensor& target_features) {
    RTP_LLM_PROFILE_SCOPE("executor.pp.dspark_commit_prepare");

    const bool cp_enabled = parallelism_config_.local_cp_enabled();
    RTP_LLM_CHECK_WITH_INFO(target_features.defined() && target_features.dim() == 2,
                            "PP DSpARK commit requires 2-D target features");
    /** CP checks feature rows against the padded local token count in handleInputs. */
    RTP_LLM_CHECK_WITH_INFO(cp_enabled || target_features.size(0) == commit_input.combo_tokens.numel(),
                            "PP DSpARK commit feature rows %ld do not match input rows %ld",
                            target_features.size(0),
                            commit_input.combo_tokens.numel());

    mtp::prepareDSparkCommitInput(commit_input, target_features);
}

void PPExecutor::sampleTokens(const PPExecutionPlan& plan,
                              const GptModelOutputs& model_output,
                              PPExecutionResult&     result) {
    const auto stream_count = plan.sampling_plan.request_ids.size(0);
    result.request_ids      = plan.sampling_plan.request_ids.to(torch::kCPU).contiguous();
    result.request_errors.assign(stream_count, ErrorInfo::OkStatus());
    result.prompt_logits.resize(stream_count);
    const auto intermediate_count = intermediateCount(plan.intermediate_chunk_mask);
    if (intermediate_count > 0) {
        RTP_LLM_CHECK_WITH_INFO(chunked_prefill_enabled_ && !plan.is_decode
                                    && plan.intermediate_chunk_mask.numel() == stream_count,
                                "intermediate rows require a per-request speculative prefill mask");
        RTP_LLM_CHECK_WITH_INFO(!is_dspark_ || intermediate_count == stream_count,
                                "DSpARK does not support mixed chunk phases");
        result.new_token_ids = is_dspark_ ? torch::empty({stream_count, 0}, torch::kInt32) :
                                           torch::zeros({stream_count, 1}, torch::kInt32);
        result.new_token_lengths = torch::zeros({stream_count}, torch::kInt32);
        if (intermediate_count == stream_count) {
            return;
        }
        RTP_LLM_CHECK_WITH_INFO(!plan.model_input.need_all_logits,
                                "mixed MTP chunks do not support full prompt logits/loss");
        const auto rows = finalPrefillRows(plan.intermediate_chunk_mask);
        PPExecutionPlan final_plan = plan;
        final_plan.intermediate_chunk_mask = torch::Tensor();
        final_plan.sampling_plan = selectPPSamplingRows(plan.sampling_plan, rows);
        final_plan.output_config.prompt_logits_requests.clear();
        if (!plan.output_config.prompt_logits_requests.empty()) {
            for (int64_t i = 0; i < rows.numel(); ++i) {
                final_plan.output_config.prompt_logits_requests.push_back(
                    plan.output_config.prompt_logits_requests.at(rows.data_ptr<int64_t>()[i]));
            }
        }
        GptModelOutputs final_output = model_output;
        if (model_output.logits.size(0) == stream_count) {
            final_output.logits = model_output.logits.index_select(0, rows.to(model_output.logits.device()));
            if (model_output.hidden_states.defined()) {
                final_output.hidden_states = model_output.hidden_states.index_select(
                    0, rows.to(model_output.hidden_states.device()));
            }
        } else {
            RTP_LLM_CHECK_WITH_INFO(model_output.logits.size(0) == rows.numel(),
                                    "MTP target logits must contain all rows or only final rows");
        }
        PPExecutionResult final_result;
        sampleTokens(final_plan, final_output, final_result);
        auto scatter = [&](const torch::Tensor& source) -> torch::Tensor {
            if (!source.defined()) {
                return {};
            }
            RTP_LLM_CHECK_WITH_INFO(source.dim() > 0 && source.size(0) == rows.numel(),
                                    "mixed MTP output must have one leading row per final request");
            auto sizes = source.sizes().vec();
            sizes[0] = stream_count;
            auto destination = torch::zeros(sizes, source.options().device(torch::kCPU));
            destination.index_copy_(0, rows, source.to(torch::kCPU));
            return destination;
        };
        result.new_token_ids = scatter(final_result.new_token_ids);
        result.new_token_lengths = scatter(final_result.new_token_lengths);
        result.logits = scatter(final_result.logits);
        result.softmax_probs = scatter(final_result.softmax_probs);
        result.cum_log_probs = scatter(final_result.cum_log_probs);
        result.all_probs = scatter(final_result.all_probs);
        result.hidden_states = scatter(final_result.hidden_states);
        for (int64_t i = 0; i < rows.numel(); ++i) {
            const auto row = rows.data_ptr<int64_t>()[i];
            result.request_errors[row] = std::move(final_result.request_errors[i]);
            result.prompt_logits[row] = std::move(final_result.prompt_logits[i]);
        }
        return;
    }
    if (plan.model_input.is_fake_stream) {
        /** Supply target-result shapes for the draft chain without creating request sampling state. */
        if (sp_enabled_) {
            const auto token_count   = static_cast<int64_t>(plan.is_decode ? propose_step_ + 1 : 1);
            result.new_token_ids     = torch::zeros({stream_count, token_count}, torch::kInt32);
            result.new_token_lengths = torch::full({stream_count}, token_count, torch::kInt32);
        }
        return;
    }
    batch_stream_processor_->initSamplingStates(plan.sampling_plan, sampling_states_, result);
    if (sp_enabled_ && plan.is_decode) {
        verifyDraftTokens(plan, model_output.logits, result);
    } else {
        auto inputs = batch_stream_processor_->gatherSamplerInputs(
            plan.sampling_plan, plan.output_config, model_output.logits, sampling_states_);
        auto sampler_output = sampler_->forward(inputs);
        batch_stream_processor_->fillExecutionResult(plan, model_output, sampler_output, result);
    }
    if (sp_enabled_ && !plan.is_decode) {
        result.new_token_lengths = torch::ones({result.new_token_ids.size(0)}, torch::kInt32);
    }
}

GptModelInputs PPExecutor::prepareDSparkProposeInput(const GptModelInputs& target_input,
                                                     bool                  is_decode,
                                                     const torch::Tensor&  new_token_ids,
                                                     const torch::Tensor&  new_token_lengths) {
    auto       draft_input    = target_input;
    const auto batch_size     = new_token_ids.size(0);
    auto       prefix_lengths = target_input.prefix_lengths.to(torch::kCPU).to(torch::kInt32).contiguous();
    RTP_LLM_CHECK_WITH_INFO(prefix_lengths.numel() == batch_size,
                            "PP DSpARK prefix length count %ld does not match batch size %ld",
                            prefix_lengths.numel(),
                            batch_size);

    torch::Tensor anchors;
    torch::Tensor committed_ends;
    if (is_decode) {
        auto last_indexes = (new_token_lengths.to(torch::kLong) - 1).unsqueeze(1);
        anchors           = new_token_ids.gather(1, last_indexes).reshape({batch_size});
        committed_ends    = prefix_lengths + new_token_lengths;
    } else {
        auto input_lengths = target_input.input_lengths.to(torch::kCPU).to(torch::kInt32).contiguous();
        RTP_LLM_CHECK_WITH_INFO(input_lengths.numel() == batch_size,
                                "PP DSpARK input length count %ld does not match batch size %ld",
                                input_lengths.numel(),
                                batch_size);
        anchors        = new_token_ids.reshape({batch_size}).contiguous();
        committed_ends = prefix_lengths + input_lengths;
    }
    mtp::prepareDSparkProposeInput(draft_input,
                                   anchors,
                                   committed_ends,
                                   propose_step_,
                                   dspark_mask_token_id_,
                                   dspark_propose_input_buffers_,
                                   buffer_holder_);
    /** Only COMMIT publishes persistent draft KV state. */
    draft_input.request_id            = torch::Tensor();
    draft_input.request_pd_separation = torch::Tensor();
    draft_input.cache_keys            = torch::Tensor();
    return draft_input;
}

void PPExecutor::fillFailedDraftRows(PPExecutionResult& result) {
    /** Replace failed rows with draft placeholders; request_errors prevents their commit. */
    auto& new_token_ids     = result.new_token_ids;
    auto& new_token_lengths = result.new_token_lengths;
    for (int64_t row = 0; row < new_token_lengths.numel(); ++row) {
        if (result.request_errors[row].hasError()) {
            new_token_ids[row].zero_();
            new_token_lengths[row] = 1;
        }
    }
}

torch::Tensor PPExecutor::runDraftStep(const GptModelInputs& target_input,
                                       const torch::Tensor&  draft_next_position_ids,
                                       const torch::Tensor&  target_hidden_states,
                                       const torch::Tensor&  new_token_ids,
                                       const torch::Tensor&  new_token_lengths,
                                       bool                  is_decode,
                                       torch::Tensor*        out_draft_last_hidden,
                                       const torch::Tensor&  intermediate_chunk_mask) {
    const bool cp_enabled = parallelism_config_.local_cp_enabled();

    GptModelInputs draft_input = target_input;
    torch::Tensor  proposed_token_ids;

    /** CP target inputs are already identical on TP peers. Only the tail
     * token/position changes for MTP, so do not rebroadcast all cache tables. */
    const bool compact_cp_prefill = cp_enabled && !is_dspark_ && !is_decode;
    /** 1. Prefill draft KV and prepare the first decode input when needed. */
    RTP_LLM_PROFILE_SCOPE("executor.pp.draft_prefill");
    if (compact_cp_prefill) {
        const auto batch_size = target_input.input_lengths.numel();
        const auto position_count = target_input.combo_position_ids.defined() && target_input.combo_position_ids.numel() > 0 ?
                                        batch_size * static_cast<int64_t>(position_id_len_factor_) : 0;
        if (position_count == 0) {
            draft_input.combo_position_ids = torch::Tensor();
        }
        auto tails = torch::empty({batch_size + position_count},
                                   torch::TensorOptions(torch::kInt32).pinned_memory(true));
        if (isStageRoot()) {
            RTP_LLM_CHECK_WITH_INFO(new_token_ids.defined() && new_token_ids.dim() == 2
                                        && new_token_ids.size(0) == batch_size && new_token_ids.size(1) > 0,
                                    "CP MTP needs one tail token per request");
            tails.narrow(0, 0, batch_size).copy_(new_token_ids.select(1, new_token_ids.size(1) - 1));
            if (position_count > 0) {
                RTP_LLM_CHECK_WITH_INFO(draft_next_position_ids.defined()
                                            && draft_next_position_ids.numel() == position_count,
                                        "CP MTP tail positions do not match request count");
                tails.narrow(0, batch_size, position_count).copy_(draft_next_position_ids.reshape({-1}));
            }
        }
        if (parallelism_config_.tp_size > 1) {
            execBroadcastCpu({{tails}, 0});
        }
        prepareDraftPrefillAfterTargetPrefill(
            draft_input, target_hidden_states, tails.narrow(0, 0, batch_size).reshape({batch_size, 1}),
            position_count > 0 ? tails.narrow(0, batch_size, position_count) : torch::Tensor());
    } else if (is_dspark_) {
        prepareDSparkCommitInput(draft_input, target_hidden_states);
    } else if (isStageRoot()) {
        if (is_decode) {
            prepareDraftPrefillAfterVerify(draft_input, target_hidden_states, new_token_ids, new_token_lengths);
        } else {
            prepareDraftPrefillAfterTargetPrefill(
                draft_input, target_hidden_states, new_token_ids, draft_next_position_ids);
        }
    }

    if (!is_decode && !compact_cp_prefill) {
        /** CP and DSpARK hidden is rank-local; rebind it after syncing the global inputs. */
        if (cp_enabled || is_dspark_) {
            draft_input.last_hidden_states = torch::Tensor();
        }
        tpSyncModelInputs(draft_input, parallelism_config_);
        if (cp_enabled || is_dspark_) {
            draft_input.last_hidden_states = target_hidden_states;
        }
    } else if (is_decode && !is_dspark_) {
        broadcastPostRejectionInputs(draft_input);
    }

    /** 2. Draft Prefill. */
    auto draft_prefill_output = forwardDraftModel(draft_input);
    const auto intermediate_count = intermediateCount(intermediate_chunk_mask);
    if (intermediate_count > 0) {
        RTP_LLM_CHECK_WITH_INFO(!is_dspark_ && !is_decode && role_type_ == RoleType::PREFILL
                                    && intermediate_chunk_mask.numel() == target_input.input_lengths.numel(),
                                "MTP chunk mask requires one entry per prefill request");
    }
    if (intermediate_count > 0 && intermediate_count == intermediate_chunk_mask.numel()) {
        // KV is now written. Intermediate chunks have no sampled/proposed output.
        cudaSyncAndCheck();
        return {};
    }
    if (!is_dspark_) {
        if (cp_enabled) {
            /** CP returns per-request final hidden; P has no following draft decode. */
            auto draft_last_hidden = draft_model_->getMtpLastHiddenStates(target_input.input_lengths.numel());
            // sam/mtp-pp2-20261023: surface the draft's final hidden rows so the
            // PD handoff can ship propose_hidden to the decode peer (its first
            // draft step consumes them; see gate#5 in the cold-start analysis).
            if (isStageRoot() && out_draft_last_hidden != nullptr && draft_last_hidden.defined()) {
                *out_draft_last_hidden = intermediate_count > 0 ?
                    draft_last_hidden.masked_fill(intermediate_chunk_mask.to(draft_last_hidden.device()).unsqueeze(1), 0) :
                    draft_last_hidden;
            }
        } else {
            mtp::maybeOverrideLastHiddenWithMtpBuffer(
                draft_prefill_output, *draft_model_, draft_input.combo_tokens.numel());
            // sam/mtp-pp2-20261023: non-CP path keeps the draft model output
            // tail rows as the handoff hidden (same content as the MTP buffer).
            if (isStageRoot() && out_draft_last_hidden != nullptr && draft_prefill_output.all_hidden_states.defined()
                && draft_prefill_output.all_hidden_states.dim() == 2
                && draft_prefill_output.all_hidden_states.size(0) > 0) {
                torch::Tensor last_hidden;
                if (role_type_ == RoleType::PREFILL) {
                    const auto last_rows = draft_input.input_lengths.to(draft_prefill_output.all_hidden_states.device(),
                                                                        torch::kInt64).cumsum(0) - 1;
                    last_hidden = draft_prefill_output.all_hidden_states.index_select(0, last_rows);
                } else {
                    last_hidden = draft_prefill_output.all_hidden_states.narrow(
                        0, draft_prefill_output.all_hidden_states.size(0) - new_token_ids.numel(),
                        new_token_ids.numel());
                }
                *out_draft_last_hidden = intermediate_count > 0 ?
                    last_hidden.masked_fill(intermediate_chunk_mask.to(last_hidden.device()).unsqueeze(1), 0) :
                    last_hidden;
            }
        }

        if (isStageRoot()) {
            /** The PP verifier consumes deterministic proposals without a probability tensor. */
            auto proposal_logits = draft_prefill_output.logits;
            torch::Tensor final_rows;
            if (intermediate_count > 0) {
                final_rows = finalPrefillRows(intermediate_chunk_mask).to(proposal_logits.device());
                if (proposal_logits.size(0) == intermediate_chunk_mask.numel()) {
                    proposal_logits = proposal_logits.index_select(0, final_rows);
                } else {
                    RTP_LLM_CHECK_WITH_INFO(proposal_logits.size(0) == final_rows.numel(),
                                            "MTP draft logits must contain all rows or only final rows");
                }
            }
            auto draft_tokens = fast_topk_sampler_->forward(proposal_logits, 1).token_ids.to(torch::kInt32);

            if (role_type_ == RoleType::PREFILL) {
                /** No decode follows, so the sampled tensor already holds the complete proposal. */
                if (intermediate_count > 0) {
                    proposed_token_ids = torch::full({intermediate_chunk_mask.numel(), 1}, -1, draft_tokens.options());
                    proposed_token_ids.index_copy_(0, final_rows, draft_tokens.reshape({final_rows.numel(), 1}));
                } else {
                    proposed_token_ids = draft_tokens;
                }
            } else {
                const auto batch_size = new_token_ids.size(0);
                proposed_token_ids    = torch::empty({batch_size, static_cast<int64_t>(propose_step_)},
                                                  torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
                proposed_token_ids.select(1, 0).copy_(draft_tokens.flatten());
                mtp::prepareDraftDecodeAfterPrefill(
                    draft_input, draft_prefill_output.all_hidden_states, draft_tokens, position_id_len_factor_);
            }
        }
    }

    /** 3. Return earlier if we are prefill instances. */
    if (role_type_ == RoleType::PREFILL) {
        if (isStageRoot() && !is_dspark_) {
            proposed_token_ids = proposed_token_ids.to(torch::kCPU);
        }

        cudaSyncAndCheck();
        return proposed_token_ids;
    }

    /** 4. Generate proposals with DSpARK PROPOSE or incremental MTP decode. */
    RTP_LLM_PROFILE_SCOPE("executor.pp.draft_decode");
    if (is_dspark_) {
        if (isStageRoot()) {
            draft_input = prepareDSparkProposeInput(target_input, is_decode, new_token_ids, new_token_lengths);
        }
        tpSyncModelInputs(draft_input, parallelism_config_);
        draft_input.dspark_call_phase = DSparkCallPhase::PROPOSE;
        auto draft_output             = forwardDraftModel(draft_input);
        if (isStageRoot()) {
            const auto batch_size = draft_input.input_lengths.numel();
            /** Reject malformed proposals before publishing them to the next PP round. */
            RTP_LLM_CHECK_WITH_INFO(
                draft_output.draft_tokens.defined() && draft_output.draft_tokens.scalar_type() == torch::kInt32
                    && draft_output.draft_tokens.dim() == 2 && draft_output.draft_tokens.size(0) == batch_size
                    && draft_output.draft_tokens.size(1) == static_cast<int64_t>(propose_step_),
                "PP DSpARK proposal must be int32 [%ld, %zu]",
                batch_size,
                propose_step_);
            proposed_token_ids = draft_output.draft_tokens.contiguous();
        }
    } else {
        for (size_t step = 1; step < propose_step_; ++step) {
            tpSyncModelInputs(draft_input, parallelism_config_);
            auto draft_output = forwardDraftModel(draft_input);
            mtp::maybeOverrideLastHiddenWithMtpBuffer(draft_output, *draft_model_, draft_input.combo_tokens.numel());

            if (isStageRoot()) {
                const bool has_next_step = step + 1 < propose_step_;
                auto       draft_tokens  = fast_topk_sampler_->forward(draft_output.logits, 1).token_ids;
                /** Keep int32 input for the next forward; copy_ casts the final proposal directly. */
                if (has_next_step) {
                    draft_tokens = draft_tokens.to(torch::kInt32);
                }
                proposed_token_ids.select(1, step).copy_(draft_tokens.flatten());
                if (has_next_step) {
                    mtp::advanceDraftInput(draft_input,
                                           draft_output.all_hidden_states,
                                           draft_tokens,
                                           position_id_len_factor_,
                                           buffer_holder_);
                }
            }
        }
    }

    if (isStageRoot()) {
        proposed_token_ids = proposed_token_ids.to(torch::kCPU);
    }
    cudaSyncAndCheck();
    return proposed_token_ids;
}

absl::Status PPExecutor::process(const ScheduleOutput& schedule_output, int64_t schedule_time_us) {
    if (warm_up_) {
        return warmUp(schedule_output);
    }

    schedule_time_us = (schedule_time_us <= 0) ? autil::TimeUtility::currentTimeInMicroSeconds() : schedule_time_us;

    const bool report_active = metrics_reporter_ && isFirstStage() && isStageRoot()
                               && std::any_of(schedule_output.streams.begin(),
                                              schedule_output.streams.end(),
                                              [](const auto& stream) { return !stream->isFakeStream(); });
    auto tps_active_guard      = tps_reporter_.makeActiveGuard(report_active);
    auto wall_tps_active_guard = wall_tps_reporter_.makeActiveGuard(report_active);
    RTP_LLM_PROFILE_FUNCTION();

    const auto step = step_count_++;
    const auto process_begin_us = pp_step_log_ ? autil::TimeUtility::currentTimeInMicroSeconds() : 0;
    if (pp_step_log_) {
        RTP_LLM_LOG_INFO("[PPSTEP] rank=%lld step=%ld first=%d last=%d root=%d streams=%ld",
                         static_cast<long long>(parallelism_config_.world_rank),
                         static_cast<long>(step),
                         isFirstStage() ? 1 : 0,
                         isLastStage() ? 1 : 0,
                         isStageRoot() ? 1 : 0,
                         static_cast<long>(schedule_output.streams.size()));
    }

    /** 0. Admit compatible streams and prepare SP buffers. */
    auto streams = schedule_output.streams;
    if (isFirstStage() && isStageRoot()) {
        prepareStreams(streams);
    }

    /** 1. recv the plan from the previous stage */
    PPExecutionPlan plan;
    StreamGroups    scheduled_stream_groups;
    if (isFirstStage()) {
        scheduled_stream_groups = StreamGroups(streams);
        auto plan_status        = buildPlan(scheduled_stream_groups, schedule_output.finished_request_ids);
        RETURN_IF_STATUS_OR_ERROR(plan_status);
        plan = std::move(plan_status.value());
        if (isStageRoot() && stopping_ && idle_streak_ >= parallelism_config_.pp_size + 1) {
            plan.model_input.shutdown = true;
            RTP_LLM_LOG_INFO("pipeline drained, emitting shutdown sentinel to next stage");
        }
    } else {
        plan = receivePlan();
    }

    if (isLastStage() && isStageRoot()) {
        for (const auto request_id : plan.finished_request_ids) {
            sampling_states_.erase(request_id);
        }
    }

    /** 2. do the sync across the all ranks in the same stage. */
    tpSyncModelInputs(plan.model_input, parallelism_config_);
    if (parallelism_config_.tp_size > 1) {
        // Non-root PP peers receive an empty plan. Model-input sync alone does
        // not carry these control flags: all TP ranks must agree whether to
        // enter the draft collectives or advance to the next target chunk.
        const auto phase_rows = sp_enabled_ && chunked_prefill_enabled_ && plan.model_input.input_lengths.defined() ?
                                    plan.model_input.input_lengths.numel() : 0;
        auto control = torch::zeros({2 * phase_rows + 2}, torch::TensorOptions(torch::kInt64).pinned_memory(true));
        auto* data = control.data_ptr<int64_t>();
        if (isStageRoot()) {
            data[0] = plan.is_decode;
            data[1] = plan.intermediate_chunk_mask.defined() && plan.intermediate_chunk_mask.numel() > 0;
            if (data[1]) {
                intermediateCount(plan.intermediate_chunk_mask);
                RTP_LLM_CHECK_WITH_INFO(plan.intermediate_chunk_mask.numel() == phase_rows,
                                        "PP chunk mask does not match synchronized request rows");
                for (int64_t row = 0; row < phase_rows; ++row) {
                    data[row + 2] = plan.intermediate_chunk_mask.data_ptr<bool>()[row];
                    data[2 + phase_rows + row] = plan.pd_publish_begin.data_ptr<int64_t>()[row];
                }
            }
        }
        execBroadcastCpu({{control}, 0});
        plan.is_decode = data[0] != 0;
        plan.intermediate_chunk_mask = data[1] ? control.narrow(0, 2, phase_rows).to(torch::kBool) : torch::Tensor();
        plan.pd_publish_begin = data[1] ? control.narrow(0, 2 + phase_rows, phase_rows) : torch::Tensor();
    }

    releaseAllModelBuffers();

    /** 3. Wait on this slot's previous sends before resetting it. CUDA waits order subsequent operations on the current
     * stream after communication. */
    auto& inflight = slots_[current_slot_];
    waitAll(inflight.plan_sends, "plan send completion");
    waitAll(inflight.activation_sends, "activation send completion");
    waitAll(inflight.execution_result_sends, "execution result send completion");
    inflight.reset();
    inflight.skip_run = plan.model_input.skip_run;
    obj_log_active_   = pp_step_log_ && (step < 256 || !inflight.skip_run || inflight.skip_run != last_step_skip_run_);
    last_step_skip_run_ = inflight.skip_run;
    if (obj_log_active_) {
        RTP_LLM_LOG_INFO("[PPSTEP] rank=%lld step=%ld skip_run=%d slot=%ld",
                         static_cast<long long>(parallelism_config_.world_rank),
                         static_cast<long>(step),
                         inflight.skip_run ? 1 : 0,
                         static_cast<long>(current_slot_));
        if (plan.intermediate_chunk_mask.defined() && !inflight.skip_run) {
            const auto mid = intermediateCount(plan.intermediate_chunk_mask);
            RTP_LLM_LOG_INFO("[PPPHASE] rank=%lld step=%ld rows=%ld intermediate=%ld final=%ld",
                             static_cast<long long>(parallelism_config_.world_rank), static_cast<long>(step),
                             static_cast<long>(plan.intermediate_chunk_mask.numel()), static_cast<long>(mid),
                             static_cast<long>(plan.intermediate_chunk_mask.numel() - mid));
        }
    }
    if (isFirstStage() && isStageRoot()) {
        inflight.stream_groups    = std::move(scheduled_stream_groups);
        inflight.schedule_time_us = schedule_time_us;
        // Freeze dispatch geometry before cursors advance past pending chunk results.
        for (const auto& stream : inflight.stream_groups.allStreams()) {
            inflight.round_snapshot.push_back(
                {static_cast<int64_t>(stream->currentBatchSize()),
                 static_cast<int64_t>(stream->currentExecuteTokenSize()),
                 stream->isContextStream() && stream->isChunkStream(),
                 stream->enableFastGen() && stream->isContextStream() && stream->ppOutstandingResults() > 0});
        }
    }

    /** 4. send the plan to next stage  */
    if (!isLastStage()) {
        asyncSendPlan(plan, !isStageRoot(), inflight.plan_sends);
    }

    /** 5. run the batch. */
    if (!plan.model_input.skip_run) {
        PPTickets             tensor_receives;
        PPIntermediateTensors input_tensors;
        PPIntermediateTensors output_tensors;

        if (!isFirstStage()) {
            input_tensors = receiveTensors(tensor_receives);
            waitAll(tensor_receives, "intermediate tensors from previous stage");
            if (obj_log_active_) {
                for (const auto& tensor_entry : input_tensors.tensors) {
                    if (tensor_entry.second.numel() == 0) {
                        continue;
                    }
                    const auto& t     = tensor_entry.second;
                    auto        cheap = t.flatten().slice(0, 0, std::min<int64_t>(t.numel(), 256)).to(torch::kCPU);
                    int64_t     h     = 1469598103934665603LL;
                    const auto* p     = static_cast<const int16_t*>(cheap.data_ptr());
                    for (int64_t i = 0; i < cheap.numel() / 2; ++i) {
                        h = (h ^ static_cast<int64_t>(p[i])) * 1099511628211LL;
                    }
                    RTP_LLM_LOG_INFO("[PPTENS] rank=%lld recv key=%s numel=%ld head_hash=%lx",
                                     static_cast<long long>(parallelism_config_.world_rank),
                                     tensor_entry.first.c_str(),
                                     static_cast<long>(t.numel()),
                                     static_cast<unsigned long>(h));
                }
            }
        }

        if (profile_step_start_) {
            profile_step_start_();
        }

        // Host-wall intervals only: retain the production stream/sync behavior.
        // Exclude the incoming plan/activation wait from stage service time.
        const auto pass_begin_us = obj_log_active_ ? autil::TimeUtility::currentTimeInMicroSeconds() : 0;
        int64_t target_us = 0, draft_us = 0, sampling_us = 0, pd_publish_us = 0, handoff_us = 0;
        GptModelInputs& local_model_input = plan.model_input;
        if (cache_manager_) {
            cache_manager_->zeroBlocks(local_model_input.kv_cache_blocks_to_zero);
            local_model_input.kv_cache_blocks_to_zero = torch::Tensor();
            if (local_model_input.kv_cache_update_mapping.defined()) {
                cache_manager_->blockBatchCopy(local_model_input.kv_cache_update_mapping);
            }
        }

        const bool force = isStageRoot() && enable_detail_log_;
        if (force) {
            RTP_LLM_LOG_INFO("model_input: %s", local_model_input.debugString(force).c_str());
        } else {
            RTP_LLM_LOG_TRACE("model_input: %s", local_model_input.debugString(force).c_str());
        }
        if (model_inputs_logger_) {
            model_inputs_logger_->log(local_model_input, ModelInputsModelRole::NORMAL, model_->model_id_);
        }

        const bool    cp_enabled = parallelism_config_.local_cp_enabled();
        torch::Tensor saved_input_lengths;
        if (cp_enabled && !plan.is_decode && isLastStage()) {
            /** CP mutates CPU lengths. Preserve global rows on every peer so
             * the following MTP prefill can reuse the synchronized inputs. */
            saved_input_lengths = torch::empty(local_model_input.input_lengths.sizes(),
                                               torch::TensorOptions(torch::kInt32).pinned_memory(true));
            saved_input_lengths.copy_(local_model_input.input_lengths);
        }
        // The PD publish decision needs the global chunk length on every rank,
        // but CP rewrites input_lengths in place to this rank's shard.
        torch::Tensor pd_global_input_lengths;
        if (!local_model_input.is_fake_stream && !plan.is_decode && role_type_ == RoleType::PREFILL
            && local_model_input.input_lengths.defined()) {
            pd_global_input_lengths = local_model_input.input_lengths.to(torch::kCPU).to(torch::kInt32).clone();
        }
        const auto target_begin_us = obj_log_active_ ? autil::TimeUtility::currentTimeInMicroSeconds() : 0;
        if (plan.pd_publish_begin.defined() && pd_global_input_lengths.defined()) {
            auto end_tokens = local_model_input.prefix_lengths.to(torch::kCPU).to(torch::kInt64)
                              + pd_global_input_lengths;
            local_model_input.pd_chunk_window = torch::stack({plan.pd_publish_begin, end_tokens}, 1);
        }
        auto model_output = model_->forwardPP(
            local_model_input, isFirstStage() ? nullptr : &input_tensors, isLastStage() ? nullptr : &output_tensors);
        local_model_input.pd_chunk_window = torch::Tensor();
        if (saved_input_lengths.defined()) {
            local_model_input.input_lengths = std::move(saved_input_lengths);
        }

        if (!local_model_input.is_fake_stream && !plan.is_decode && role_type_ == RoleType::PREFILL) {
            // PP worker ranks finish their stage of each context stream here, but the
            // stage-root result dispatch that normally holds/publishes PD-sep KV blocks
            // only runs on the first-stage root. Publish this rank's stage-local blocks
            // from the plan data (identical on every rank), so the decode side can load
            // every stage's layers.
            const auto publish_begin_us = obj_log_active_ ? autil::TimeUtility::currentTimeInMicroSeconds() : 0;
            publishPdPlanRequests(plan, pd_global_input_lengths);
            if (obj_log_active_) {
                pd_publish_us = autil::TimeUtility::currentTimeInMicroSeconds() - publish_begin_us;
            }
        }

        if (expert_balancer_) {
            RtpLLMExecutorMetricsCollector collector;
            expert_balancer_->stepForward(*model_, collector, !local_model_input.is_fake_stream);
        }

        // Keep the host wait by default. The opt-out relies on stream-ordered NCCL
        // and ticket-owned activation storage until the send completes.
        if (round_fwd_event_sync_) {
            auto forward_done = cuda_graph::makeGraphEvent();
            forward_done.record(cuda_graph::graphGetCurrentStream());
            forward_done.synchronize();
        }
        // Drain side-stream state/cache writes before scheduling the next chunk.
        // The explicit diagnostic opt-out does not prove cross-round safety.
        if (round_device_sync_) {
            cudaDeviceSynchronize();
        }

        if (obj_log_active_) {
            // Publication was historically included in PPTARGET. Account for
            // it separately here without moving it relative to GPU execution.
            target_us = autil::TimeUtility::currentTimeInMicroSeconds() - target_begin_us - pd_publish_us;
        }
        if (obj_log_active_ && isStageRoot()) {
            RTP_LLM_LOG_INFO("[PPTARGET] rank=%lld step=%ld rows=%ld elapsed_us=%ld",
                             static_cast<long long>(parallelism_config_.world_rank), static_cast<long>(step),
                             static_cast<long>(local_model_input.input_lengths.numel()),
                             static_cast<long>(autil::TimeUtility::currentTimeInMicroSeconds() - target_begin_us));
        }
        if (!isLastStage()) {
            const auto handoff_begin_us = obj_log_active_ ? autil::TimeUtility::currentTimeInMicroSeconds() : 0;
            asyncSendTensors(output_tensors, inflight.activation_sends);
            if (obj_log_active_) {
                handoff_us += autil::TimeUtility::currentTimeInMicroSeconds() - handoff_begin_us;
            }
            // Chunked prefill: release fastgen context streams as soon as the chunk
            // has left stage 0 so the pipeline fills. Re-scheduling is gated by
            // pp_outstanding_results_ in PPScheduler (the final chunk must not
            // re-dispatch before its result finishes the stream).
            if (isFirstStage() && isStageRoot()) {
                for (const auto& stream : inflight.stream_groups.allStreams()) {
                    if (chunked_prefill_enabled_ && stream->enableFastGen() && stream->isContextStream()
                        && !stream->isFakeStream()) {
                        stream->clearPPInflight();
                    }
                }
            }
        } else {
            PPExecutionResult execution_result;
            const auto sampling_begin_us = obj_log_active_ ? autil::TimeUtility::currentTimeInMicroSeconds() : 0;
            if (isStageRoot()) {
                sampleTokens(plan, model_output, execution_result);
                if (sp_enabled_ && (!is_dspark_ || intermediateCount(plan.intermediate_chunk_mask) == 0)) {
                    if (!plan.model_input.is_fake_stream) {
                        clipNewTokenLengths(plan.sampling_plan, execution_result);
                    }
                    fillFailedDraftRows(execution_result);
                    if (plan.intermediate_chunk_mask.defined()) {
                        execution_result.new_token_lengths.masked_fill_(plan.intermediate_chunk_mask, 0);
                    }
                }
            }

            if (obj_log_active_) {
                sampling_us = autil::TimeUtility::currentTimeInMicroSeconds() - sampling_begin_us;
            }
            if (sp_enabled_) {
                mtp::maybeOverrideLastHiddenWithMtpBuffer(
                    model_output, *model_, cp_enabled ? -1 : plan.model_input.combo_tokens.numel());

                /** Only model_input carries the target phase to every TP rank. */
                // sam/mtp-pp2-20261023: also capture the draft's final hidden
                // into the PP result so the handoff can ship propose_hidden.
                torch::Tensor draft_last_hidden;
                const auto draft_mask = !is_dspark_ ? plan.intermediate_chunk_mask : torch::Tensor();
                auto draft_tail_tokens = execution_result.new_token_ids;
                if (isStageRoot() && intermediateCount(draft_mask) > 0) {
                    RTP_LLM_CHECK_WITH_INFO(plan.draft_next_token_ids.defined()
                                                && plan.draft_next_token_ids.sizes() == execution_result.new_token_ids.sizes(),
                                            "MTP lookahead and sampled tails must have one row per request");
                    draft_tail_tokens = torch::where(draft_mask.unsqueeze(1), plan.draft_next_token_ids,
                                                      execution_result.new_token_ids);
                }
                const auto draft_begin_us = obj_log_active_ ? autil::TimeUtility::currentTimeInMicroSeconds() : 0;
                execution_result.propose_token_ids = runDraftStep(plan.model_input,
                                                                  plan.draft_next_position_ids,
                                                                  model_output.all_hidden_states,
                                                                  draft_tail_tokens,
                                                                  execution_result.new_token_lengths,
                                                                  plan.model_input.is_target_verify,
                                                                  &draft_last_hidden,
                                                                  draft_mask);
                if (obj_log_active_) {
                    draft_us = autil::TimeUtility::currentTimeInMicroSeconds() - draft_begin_us;
                }
                if (obj_log_active_ && isStageRoot()) {
                    RTP_LLM_LOG_INFO("[PPDRAFT] rank=%lld step=%ld rows=%ld elapsed_us=%ld",
                                     static_cast<long long>(parallelism_config_.world_rank), static_cast<long>(step),
                                     static_cast<long>(plan.model_input.input_lengths.numel()),
                                     static_cast<long>(autil::TimeUtility::currentTimeInMicroSeconds() - draft_begin_us));
                }
                if (draft_last_hidden.defined() && !plan.output_config.return_hidden_states) {
                    execution_result.hidden_states = draft_last_hidden.to(torch::kCPU).contiguous();
                }
            }

            const auto handoff_begin_us = obj_log_active_ ? autil::TimeUtility::currentTimeInMicroSeconds() : 0;
            if (isStageRoot()) {
                if (!plan.model_input.is_fake_stream
                    && (!is_dspark_ || intermediateCount(plan.intermediate_chunk_mask) == 0)) {
                    advanceSamplingStates(plan.sampling_plan, execution_result);
                }
                asyncSendExecutionResult(execution_result, inflight.execution_result_sends);
            }
            if (obj_log_active_) {
                handoff_us += autil::TimeUtility::currentTimeInMicroSeconds() - handoff_begin_us;
            }
        }

        if (obj_log_active_ && isStageRoot()) {
            const auto done_us = autil::TimeUtility::currentTimeInMicroSeconds();
            RTP_LLM_LOG_INFO("[PPSTEP] rank=%lld step=%ld streams=%ld phase=done begin_us=%ld done_us=%ld "
                             "wall_us=%ld process_us=%ld target_us=%ld draft_us=%ld sampling_us=%ld "
                             "pd_publish_us=%ld handoff_us=%ld",
                             static_cast<long long>(parallelism_config_.world_rank), static_cast<long>(step),
                             static_cast<long>(plan.model_input.input_lengths.numel()),
                             static_cast<long>(pass_begin_us), static_cast<long>(done_us),
                             static_cast<long>(done_us - pass_begin_us), static_cast<long>(done_us - process_begin_us),
                             static_cast<long>(target_us), static_cast<long>(draft_us), static_cast<long>(sampling_us),
                             static_cast<long>(pd_publish_us), static_cast<long>(handoff_us));
        }
        if (profile_step_finish_) {
            profile_step_finish_();
        }
    }

    current_slot_ = (current_slot_ + 1) % slots_.size();

    /** 6. recv the execution result of next batch and process it. */
    auto& next_batch                = slots_[current_slot_];
    bool  received_result_this_step = false;
    if (isFirstStage() && isStageRoot() && !next_batch.skip_run) {
        // A fake batch's result is not real progress; it must not reset the drain counter.
        received_result_this_step = !next_batch.stream_groups.isFakeStream();

        const auto& stream_groups            = next_batch.stream_groups;
        auto        token_counts_by_priority = stream_groups.tokenCountsByPriority();
        RETURN_IF_STATUS_ERROR(processExecutionResult(next_batch));

        const int64_t tps_execute_time_us =
            autil::TimeUtility::currentTimeInMicroSeconds() - next_batch.schedule_time_us;
        if (metrics_reporter_ && !stream_groups.isFakeStream() && tps_execute_time_us > 0) {
            RtpLLMTokenPSMetricsCollector tps_collector;
            tps_collector.addTokenSize(stream_groups.contextExecuteTokenSize(),
                                       stream_groups.contextExecuteTokenSizeWithCache(),
                                       stream_groups.totalDecodeBatchSize(),
                                       stream_groups.modelExecuteTokenSize(),
                                       tps_execute_time_us);
            tps_collector.addTokenSizeByPriority(token_counts_by_priority, tps_execute_time_us);
            tps_reporter_.report(&tps_collector);
            wall_tps_reporter_.report(&tps_collector);
        }
    }

    if (isFirstStage() && isStageRoot() && !plan.model_input.shutdown) {
        // Idle = no real request (skip_run or fake-stream placeholder) and no real result;
        // fake batches must not reset the counter, or DP+PP never emits the sentinel.
        const bool no_work   = plan.model_input.skip_run || plan.model_input.is_fake_stream;
        const bool no_result = !received_result_this_step;
        idle_streak_         = (no_work && no_result) ? idle_streak_ + 1 : 0;
    }
    if (plan.model_input.shutdown) {
        shutdown_completed_ = true;
    }
    return absl::OkStatus();
}

bool PPExecutor::updateEplbConfig(const EPLBConfig& config) {
    if (expert_balancer_) {
        return expert_balancer_->updateEplbConfig(config);
    }
    return true;
}

}  // namespace rtp_llm
