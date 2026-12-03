#include "rtp_llm/cpp/model_rpc/LocalRpcServer.h"
#include "rtp_llm/cpp/utils/DevicePin.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

#if USING_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#endif

namespace rtp_llm {

grpc::Status LocalRpcServer::RlControl(grpc::ServerContext*      context,
                                       const RlControlRequestPB* request,
                                       RlControlResponsePB*      response) {
    if (!engine_ || !engine_->rlEnabled()) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "RTP_LLM_RL_MODE is not enabled"};
    }
    auto&                       rl = rl_control_;
    std::lock_guard<std::mutex> lock(rl.mutex);
    const auto&                 parallel = maga_init_params_.parallelism_config;

    const auto op = request->operation();
    // Explicitly unsupported contract stubs are side-effect free and never fail the replica.
    const bool sleep_control = op == RlControlRequestPB::SLEEP || op == RlControlRequestPB::WAKE_UP;
    if ((sleep_control && !maga_init_params_.kv_cache_config.enable_rl_vmm_sleep)
        || op == RlControlRequestPB::WRITE_BUCKET || op == RlControlRequestPB::RELEASE_KV_CACHE
        || op == RlControlRequestPB::RESTORE_KV_CACHE) {
        return {grpc::StatusCode::UNIMPLEMENTED,
                "RL operation is reserved in the protocol contract but not yet implemented on this build"};
    }

    const bool protocol3 = request->protocol_version() == 3;
    const bool multi_dp  = parallel.dp_size > 1 || parallel.ep_size > parallel.tp_size;
    if (multi_dp && !protocol3) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "multi-DP/cross-DP EP RL requires protocol 3"};
    }
    if (protocol3) {
        if (parallel.pp_size != 1 || parallel.world_size != parallel.tp_size * parallel.dp_size
            || parallel.world_rank < 0 || parallel.world_rank >= parallel.world_size
            || request->expected_world_rank() != parallel.world_rank
            || request->expected_world_size() != parallel.world_size
            || request->expected_tp_size() != parallel.tp_size || request->expected_dp_size() != parallel.dp_size
            || request->expected_ep_size() != parallel.ep_size) {
            return {grpc::StatusCode::FAILED_PRECONDITION, "RL protocol-3 world rank or topology mismatch"};
        }
    } else if ((request->protocol_version() != 0 && request->protocol_version() != 2) || parallel.pp_size != 1
               || parallel.dp_size != 1 || parallel.world_size != parallel.tp_size) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "single-replica RL requires protocol 2"};
    }

    const auto version = engine_->rlModelVersion();
    if (op != RlControlRequestPB::STATUS && rl.phase == RlControlPhase::Failed) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "RL replica failed; restart every replica rank"};
    }
    if (op != RlControlRequestPB::STATUS && request->expected_version() != version) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "stale or missing expected model version"};
    }
    if ((op == RlControlRequestPB::WRITE_WEIGHT || op == RlControlRequestPB::COMMIT_UPDATE)
        && (rl.phase != RlControlPhase::Updating || request->update_id() != rl.update_id)) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "no matching active weight transaction"};
    }
    if ((op == RlControlRequestPB::BEGIN_UPDATE || op == RlControlRequestPB::RESUME)
        && rl.phase != RlControlPhase::Paused) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "operation requires a paused replica"};
    }
    if (op == RlControlRequestPB::PAUSE && rl.phase != RlControlPhase::Running && rl.phase != RlControlPhase::Paused) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "cannot pause an active weight transaction"};
    }

    bool wake_weights = false;
    bool wake_kv      = false;
    if (sleep_control && rl.phase != RlControlPhase::Running && rl.phase != RlControlPhase::Paused) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "cannot change memory residency during a refit"};
    }
    if (op == RlControlRequestPB::SLEEP && (request->sleep_level() != 2 || request->memory_tags_size() != 0)) {
        return {grpc::StatusCode::INVALID_ARGUMENT, "sleep requires level 2 and no memory tags"};
    }
    if (op == RlControlRequestPB::WAKE_UP) {
        if (rl.phase != RlControlPhase::Paused || request->memory_tags_size() == 0) {
            return {grpc::StatusCode::FAILED_PRECONDITION, "wake requires a paused replica and at least one tag"};
        }
        for (const auto& tag : request->memory_tags()) {
            if (tag == "weights" && !wake_weights) wake_weights = true;
            else if (tag == "kv_cache" && !wake_kv) wake_kv = true;
            else return {grpc::StatusCode::INVALID_ARGUMENT, "unknown or repeated wake tag: " + tag};
        }
    }
    if ((op == RlControlRequestPB::BEGIN_UPDATE || op == RlControlRequestPB::WRITE_WEIGHT
         || op == RlControlRequestPB::COMMIT_UPDATE) && !engine_->rlWeightsMapped()) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "weights must be mapped before refit"};
    }
    if (op == RlControlRequestPB::RESUME && (!engine_->rlWeightsReady() || !engine_->rlKVCacheReady())) {
        return {grpc::StatusCode::FAILED_PRECONDITION, "resume requires refitted weights and mapped KV"};
    }
    uint64_t released_bytes       = 0;
    uint64_t trim_reserved_before = 0;
    uint64_t trim_reserved_after  = 0;
    uint64_t trim_wall_ns         = 0;
    int64_t  timeout_ms           = request->timeout_ms();
    if (op != RlControlRequestPB::STATUS) {
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   context->deadline() - std::chrono::system_clock::now())
                                   .count();
        timeout_ms = std::min(timeout_ms, static_cast<int64_t>(remaining));
        if (timeout_ms <= 0 || timeout_ms > 600000) {
            return {grpc::StatusCode::INVALID_ARGUMENT, "control timeout must be in (0, 600000] ms"};
        }
    }
    if (op == RlControlRequestPB::BEGIN_UPDATE
        && (request->max_buffer_bytes() == 0 || request->global_step() < rl.global_step)) {
        return {grpc::StatusCode::INVALID_ARGUMENT, "invalid update buffer limit or global step"};
    }

    auto require_ok = [](const absl::Status& status) {
        if (!status.ok()) {
            throw std::runtime_error(status.ToString());
        }
    };

    try {
        setCurrentThreadDevice(parallel.local_rank);
        switch (op) {
            case RlControlRequestPB::STATUS:
                break;
            case RlControlRequestPB::PAUSE:
                require_ok(engine_->rlPause(timeout_ms));
                rl.phase = RlControlPhase::Paused;
                break;
            case RlControlRequestPB::RESUME:
                require_ok(engine_->rlResume(timeout_ms));
                rl.phase = RlControlPhase::Running;
                break;
            case RlControlRequestPB::SLEEP: {
                if (rl.phase == RlControlPhase::Running) {
                    require_ok(engine_->rlPause(timeout_ms));
                    rl.phase = RlControlPhase::Paused;
                }
                require_ok(engine_->rlClearCache());
#if USING_CUDA
                RTP_LLM_CHECK(cudaDeviceSynchronize() == cudaSuccess);
#endif
                released_bytes = engine_->rlSetKVMapping(false);
                if (engine_->rlWeightsMapped()) {
                    py::gil_scoped_acquire gil;
                    released_bytes += weight_manager_.attr("rl_unmap_weights")().cast<uint64_t>();
                    engine_->rlSetWeightsMapped(false);
                }
#if USING_CUDA
                {
                    // Return the allocator's cached free segments to the device once KV and
                    // weights are unmapped, so the co-located trainer can use them.
                    const auto device     = parallel.local_rank;
                    trim_reserved_before  = c10::cuda::CUDACachingAllocator::getDeviceStats(device)
                                               .reserved_bytes[0]
                                               .current;
                    const auto trim_start = std::chrono::steady_clock::now();
                    c10::cuda::CUDACachingAllocator::emptyCache();
                    trim_wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - trim_start)
                                       .count();
                    trim_reserved_after = c10::cuda::CUDACachingAllocator::getDeviceStats(device)
                                              .reserved_bytes[0]
                                              .current;
                }
#endif
                break;
            }
            case RlControlRequestPB::WAKE_UP: {
                if (wake_weights && !engine_->rlWeightsMapped()) {
                    py::gil_scoped_acquire gil;
                    weight_manager_.attr("rl_remap_weights")();
                    engine_->rlSetWeightsMapped(true);
                }
                if (wake_kv) engine_->rlSetKVMapping(true);
                break;
            }
            case RlControlRequestPB::BEGIN_UPDATE: {
                if (!engine_->rlPaused()) {
                    throw std::runtime_error("native engine has not acknowledged quiescence");
                }
                try {
                    py::gil_scoped_acquire gil;
                    if (request->expected_source_names_size() == 0) {
                        weight_manager_.attr("rl_begin")(request->max_buffer_bytes());
                    } else {
                        py::list expected_sources;
                        for (const auto& name : request->expected_source_names()) {
                            expected_sources.append(py::str(name));
                        }
                        weight_manager_.attr("rl_begin")(request->max_buffer_bytes(), expected_sources);
                    }
                } catch (const py::error_already_set& py_err) {
                    throw std::runtime_error(py_err.what());
                }
                rl.update_id = version.substr(0, version.rfind(':') + 1) + std::to_string(rl.version_sequence + 1);
                rl.pending_global_step = request->global_step();
                rl.received_weights    = 0;
                rl.applied_weights     = 0;
                rl.phase               = RlControlPhase::Updating;
                break;
            }
            case RlControlRequestPB::WRITE_WEIGHT: {
                try {
                    py::gil_scoped_acquire gil;
                    weight_manager_.attr("rl_push")(request->weight_name(),
                                                    py::bytes(request->cuda_ipc_metadata()),
                                                    static_cast<double>(timeout_ms) / 1000.0);
                } catch (const py::error_already_set& py_err) {
                    throw std::runtime_error(py_err.what());
                }
                ++rl.received_weights;
                break;
            }
            case RlControlRequestPB::COMMIT_UPDATE: {
                try {
                    py::gil_scoped_acquire gil;
                    auto                   counts =
                        weight_manager_.attr("rl_finish")(static_cast<double>(timeout_ms) / 1000.0).cast<py::dict>();
                    rl.applied_weights = counts["internal_tensors"].cast<uint64_t>();
                    if (counts["hf_sources"].cast<uint64_t>() != rl.received_weights) {
                        throw std::runtime_error("HF source ACK count mismatch");
                    }
                } catch (const py::error_already_set& py_err) {
                    throw std::runtime_error(py_err.what());
                }
                // Invalidate all logical prefix cache entries before publishing the new policy version.
                require_ok(engine_->rlClearCache());
                require_ok(engine_->rlSetModelVersion(rl.update_id, rl.pending_global_step));
                ++rl.version_sequence;
                rl.global_step = rl.pending_global_step;
                rl.update_id.clear();
                rl.phase = RlControlPhase::Paused;
                break;
            }
            default:
                return {grpc::StatusCode::INVALID_ARGUMENT, "unknown RL control operation"};
        }
    } catch (const std::exception& error) {
        // In-place updates cannot roll back safely; keep admission permanently closed.
        rl.phase = RlControlPhase::Failed;
        RTP_LLM_LOG_ERROR("RL control failed: %s", error.what());
        return {grpc::StatusCode::INTERNAL,
                std::string("RL control failed: ") + std::string(error.what()).substr(0, 2048)};
    }

    response->set_protocol_version(protocol3 ? 3 : 2);
    response->set_phase(rl.phaseName());
    response->set_model_version(engine_->rlModelVersion());
    response->set_update_id(rl.update_id);
    response->set_global_step(rl.global_step);
    response->set_tp_rank(parallel.tp_rank);
    response->set_tp_size(parallel.tp_size);
    response->set_world_rank(parallel.world_rank);
    response->set_world_size(parallel.world_size);
    response->set_dp_rank(parallel.dp_rank);
    response->set_dp_size(parallel.dp_size);
    response->set_ep_rank(parallel.ep_rank);
    response->set_ep_size(parallel.ep_size);
    response->set_received_weights(rl.received_weights);
    response->set_applied_weights(rl.applied_weights);
    response->set_quiescent(engine_->rlPaused());
    response->set_kv_cache_ready(engine_->rlKVCacheReady());
    response->set_kv_cache_bytes(engine_->rlKVCacheBytes());
    response->set_weights_ready(rl.phase != RlControlPhase::Failed && rl.phase != RlControlPhase::Updating
                                && engine_->rlWeightsReady());
    response->set_released_vmm_bytes(released_bytes);
    response->set_sleep_trim_reserved_before_bytes(trim_reserved_before);
    response->set_sleep_trim_reserved_after_bytes(trim_reserved_after);
    response->set_sleep_trim_wall_ns(trim_wall_ns);
#if USING_CUDA
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(parallel.local_rank);
    response->set_torch_allocated_bytes(stats.allocated_bytes[0].current);
    response->set_torch_reserved_bytes(stats.reserved_bytes[0].current);
#endif
    return grpc::Status::OK;
}

}  // namespace rtp_llm
