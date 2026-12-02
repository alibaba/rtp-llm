#include "rtp_llm/cpp/engine_base/TorchProfiler.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/AsyncProfileTrace.h"
#include "autil/TimeUtility.h"
#include <c10/core/impl/VirtualGuardImpl.h>
#include <algorithm>
#include <cctype>
#include <string>

namespace rtp_llm {
namespace tap = torch::autograd::profiler;

namespace {
// Trust-boundary limits for configure(). Every profiling config source (HTTP after
// Python sanitize, gRPC/ARPC without Python involvement, service-wide config) funnels
// through StepWindowProfiler::configure, so enforcing them here covers all callers.
constexpr size_t kMaxTraceNameLen = 64;
constexpr int    kMaxNumSteps     = 1000;

int currentProfileDevice() {
#if USING_CUDA || USING_ROCM
    // PyTorch's ROCm backend also registers the CUDA device type.
    c10::impl::VirtualGuardImpl guard(c10::DeviceType::CUDA);
    if (guard.deviceCount() > 0) {
        return guard.getDevice().index();
    }
#endif
    return -1;
}

void drainProfileDevice(int device) {
#if USING_CUDA || USING_ROCM
    if (device >= 0) {
        // Drain all streams on the device recorded at profiler start, including
        // asynchronous draft/commit work. A stream-only wait can miss its tail.
        c10::impl::VirtualGuardImpl(c10::DeviceType::CUDA).synchronizeDevice(device);
    }
#else
    (void)device;
#endif
}

// Process-wide Kineto gate. See the declaration in TorchProfiler.h.
std::atomic<bool>& kinetoSessionBusy() {
    static std::atomic<bool> busy{false};
    return busy;
}
}  // namespace
namespace detail {

std::string sanitizeTraceName(const std::string& trace_name) {
    std::string out;
    out.reserve(std::min(trace_name.size(), kMaxTraceNameLen));
    for (char c : trace_name) {
        if (out.size() >= kMaxTraceNameLen) {
            break;
        }
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(c);
        }
    }
    return out;
}

bool tryAcquireKinetoSession(const char* requestor) {
    bool expected = false;
    if (!kinetoSessionBusy().compare_exchange_strong(expected, true)) {
        RTP_LLM_LOG_WARNING(
            "torch profiler session skipped (%s): another profiler session is already active", requestor);
        return false;
    }
    return true;
}

void releaseKinetoSession() {
    kinetoSessionBusy().store(false);
}

std::unique_ptr<tap::ProfilerResult> tryDisableProfiler(DisableProfilerFn            disable_profiler,
                                                        const std::function<void()>& drain_device) {
    bool drained = true;
    if (drain_device) {
        try {
            // This scope must end before disableProfiler finalizes its events.
            // It is profiling teardown, not part of the measured forward.
            RTP_LLM_PROFILE_SCOPE("profiler.teardown(device_drain)");
            drain_device();
        } catch (const std::exception& e) {
            RTP_LLM_LOG_WARNING("failed to drain profiling device; dropping incomplete trace: %s", e.what());
            drained = false;
        } catch (...) {
            RTP_LLM_LOG_WARNING("failed to drain profiling device with unknown exception; dropping incomplete trace");
            drained = false;
        }
    }
    // Even a failed drain must pop the active Kineto state exactly once. In
    // particular, unwinding a device failure must not retry from the destructor.
    try {
        auto result = disable_profiler();
        return drained ? std::move(result) : nullptr;
    } catch (const std::exception& e) {
        RTP_LLM_LOG_WARNING("failed to disable torch profiler; dropping trace and continuing inference: %s", e.what());
    } catch (...) {
        RTP_LLM_LOG_WARNING(
            "failed to disable torch profiler with unknown exception; dropping trace and continuing inference");
    }
    return nullptr;
}

}  // namespace detail

// ---- TorchProfile ----

void CollectedProfile::save(const std::string& path) {
    kineto->save(path);
    try {
        appendAsyncProfileTrace(path, async_events);
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR(
            "failed to append cache transfer events; native trace retained at %s: %s", path.c_str(), e.what());
    } catch (...) {
        RTP_LLM_LOG_ERROR("failed to append cache transfer events; native trace retained at %s", path.c_str());
    }
}

std::atomic<size_t> TorchProfile::count_{0};

TorchProfile::TorchProfile(const std::string& prefix, std::string output_dir):
    prefix_(prefix), output_dir_(output_dir.empty() ? "." : std::move(output_dir)) {}

TorchProfile::~TorchProfile() {
    if (!stopped_) {
        try {
            stop();
        } catch (const std::exception& e) {
            RTP_LLM_LOG_WARNING("failed to save torch profiler trace during destruction: %s", e.what());
        } catch (...) {
            RTP_LLM_LOG_WARNING("failed to save torch profiler trace during destruction with unknown exception");
        }
    }
}

void TorchProfile::start() {
    if (!stopped_) {
        // Already running: keep the first enableProfiler() as the single owner.
        return;
    }
    if (!detail::tryAcquireKinetoSession(prefix_.c_str())) {
        // Another session owns Kineto; this instance stays stopped and never
        // produces a trace (stopAndCollect() is a no-op for it).
        return;
    }
    gate_acquired_ = true;
    profile_device_ = activities_.count(tpi::ActivityType::CUDA) ? currentProfileDevice() : -1;
    count_ += 1;
    stopped_ = false;
    tap::prepareProfiler(config_, activities_);
    tap::enableProfiler(config_, activities_);
    async_profile_ = AsyncProfileSession::start();
}

std::pair<std::unique_ptr<CollectedProfile>, std::string> TorchProfile::stopAndCollect() {
    if (stopped_) {
        return {nullptr, ""};
    }
    // disableProfiler() pops the active profiler state before finalizing the
    // trace. Mark this wrapper stopped first so an exception is never retried
    // from the destructor.
    stopped_ = true;
    const bool gate_acquired = gate_acquired_;
    gate_acquired_          = false;
    std::vector<AsyncProfileEvent> async_events;
    auto res = detail::tryDisableProfiler(&tap::disableProfiler, [this, &async_events] {
        try {
            drainProfileDevice(profile_device_);
        } catch (...) {
            if (async_profile_) {
                async_profile_->finish();
                async_profile_.reset();
            }
            throw;
        }
        if (async_profile_) {
            auto session = std::move(async_profile_);
            try {
                async_events = session->finish();
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("failed to collect cache transfer events; retaining native capture: %s", e.what());
            } catch (...) {
                RTP_LLM_LOG_ERROR(
                    "failed to collect cache transfer events; retaining native capture");
            }
        }
    });
    // Kineto state is popped by disableProfiler() inside tryDisableProfiler; only
    // now may another session acquire Kineto again.
    if (gate_acquired) {
        detail::releaseKinetoSession();
    }
    if (!res) {
        return {nullptr, ""};
    }
    std::string file_name = output_dir_ + "/" + prefix_ + std::to_string(count_) + ".json";
    auto        collected   = std::make_unique<CollectedProfile>();
    collected->kineto       = std::move(res);
    collected->async_events = std::move(async_events);
    return {std::move(collected), std::move(file_name)};
}

void TorchProfile::stop() {
    auto [res, file_name] = stopAndCollect();
    if (res) {
        res->save(file_name);
    }
}

// ---- ProfilerSaveWorker ----

ProfilerSaveWorker::ProfilerSaveWorker(): thread_([this] { run(); }) {}

ProfilerSaveWorker::~ProfilerSaveWorker() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_one();
    thread_.join();
}

void ProfilerSaveWorker::enqueue(std::unique_ptr<CollectedProfile> result, std::string file_name) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        tasks_.push({std::move(result), std::move(file_name)});
    }
    cv_.notify_one();
}

void ProfilerSaveWorker::run() {
    while (true) {
        SaveTask task;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
            if (stop_ && tasks_.empty()) {
                return;
            }
            task = std::move(tasks_.front());
            tasks_.pop();
        }
        RTP_LLM_LOG_INFO("saving profiler trace to %s (async)", task.file_name.c_str());
        try {
            task.result->save(task.file_name);
            RTP_LLM_LOG_INFO("profiler trace saved: %s", task.file_name.c_str());
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR("failed to save profiler trace %s: %s", task.file_name.c_str(), e.what());
        }
    }
}

// ---- StepWindowProfiler ----

StepWindowProfiler::StepWindowProfiler(const std::string& default_output_dir, int world_rank):
    default_output_dir_(default_output_dir.empty() ? "." : default_output_dir), world_rank_(world_rank) {}

StepWindowProfiler::StepScope::StepScope(StepWindowProfiler& profiler): profiler_(profiler) {
    profiler_.beginStep();
}

StepWindowProfiler::StepScope::~StepScope() {
    try {
        profiler_.endStep();
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("timeline profiler endStep failed: %s", e.what());
    } catch (...) {
        RTP_LLM_LOG_ERROR("timeline profiler endStep failed with unknown exception");
    }
}

void StepWindowProfiler::configure(bool enable, const std::string& trace_name, int start_step, int num_steps) {
    // First-come-first-served: if a profiling session is already active, ignore new requests
    // to prevent concurrent requests from repeatedly restarting the profiler.
    if (enable && enabled_.load(std::memory_order_relaxed)) {
        RTP_LLM_LOG_INFO("timeline profiling already active, ignoring new configure request");
        return;
    }
    // Trust-boundary sanitization: trace_name flows into the output file path
    // (TorchProfile::stopAndCollect concatenates output_dir + "/" + prefix + ...),
    // and gRPC/ARPC callers do not pass through the Python HTTP entry's sanitize step.
    std::string safe_trace_name = detail::sanitizeTraceName(trace_name);
    {
        std::lock_guard<std::mutex> lock(mu_);
        trace_name_ = safe_trace_name;
    }
    static constexpr int kDefaultNumSteps = 3;
    start_step_.store(std::max(0, start_step));
    num_steps_.store(num_steps > 0 ? std::min(num_steps, kMaxNumSteps) : kDefaultNumSteps);
    enabled_.store(enable);
    reconfigure_.store(true);
    RTP_LLM_LOG_INFO("timeline profiling configured: enable=%d start_step=%d num_steps=%d trace=%s",
                     int(enable),
                     start_step_.load(),
                     num_steps_.load(),
                     safe_trace_name.c_str());
}

void StepWindowProfiler::configureFromConfig(const ProfilingDebugLoggingConfig& cfg) {
    if (!cfg.gen_timeline_sync) {
        return;
    }
    configure(true, cfg.timeline_trace_name, cfg.timeline_start_step, cfg.timeline_num_steps);
}

void StepWindowProfiler::beginStep() {
    // Fast path: no profiling active and no profiler to clean up — zero cost
    if (!enabled_.load(std::memory_order_relaxed) && !has_profiler_.load(std::memory_order_relaxed)) {
        return;
    }

    if (!enabled_.load(std::memory_order_relaxed)) {
        stopProfiler("disabled");
        return;
    }

    // Handle reconfigure: stop current profiler so a new one can start with new settings
    if (reconfigure_.exchange(false)) {
        std::lock_guard<std::mutex> lock(mu_);
        if (profiler_) {
            auto [res, file_name] = profiler_->stopAndCollect();
            if (res) {
                save_worker_.enqueue(std::move(res), std::move(file_name));
            }
            profiler_.reset();
            has_profiler_.store(false, std::memory_order_relaxed);
            RTP_LLM_LOG_INFO("timeline profiler stopped for reconfigure");
        }
        waited_steps_   = 0;
        profiled_steps_ = 0;
    }

    std::lock_guard<std::mutex> lock(mu_);

    // If profiler not yet started, check if we've waited enough steps
    if (!profiler_) {
        if (waited_steps_ < start_step_.load()) {
            waited_steps_++;
            return;
        }
        // Build trace prefix
        std::string prefix = trace_name_;
        if (prefix.empty()) {
            prefix = "profiler_ts" + std::to_string(autil::TimeUtility::currentTimeInMicroSeconds());
        }
        if (prefix.back() != '_') {
            prefix += "_";
        }
        prefix += "wr" + std::to_string(world_rank_) + "_";
        profiler_ = std::make_shared<TorchProfile>(prefix, default_output_dir_);
        has_profiler_.store(true, std::memory_order_relaxed);
        profiler_->start();
        profiled_steps_ = 0;
        RTP_LLM_LOG_INFO("timeline profiler started: prefix=%s start_step=%d num_steps=%d",
                         prefix.c_str(),
                         start_step_.load(),
                         num_steps_.load());
    }
}

void StepWindowProfiler::endStep() {
    // Fast path: no profiling active and no profiler to clean up — zero cost
    if (!enabled_.load(std::memory_order_relaxed) && !has_profiler_.load(std::memory_order_relaxed)) {
        return;
    }

    if (!enabled_.load(std::memory_order_relaxed)) {
        stopProfiler("disabled");
        return;
    }

    std::lock_guard<std::mutex> lock(mu_);
    if (!profiler_) {
        return;
    }

    // Profiler is running, count steps
    profiled_steps_++;
    const int target = num_steps_.load();
    if (target > 0 && profiled_steps_ >= target) {
        enabled_.store(false);
        auto [res, file_name] = profiler_->stopAndCollect();
        if (res) {
            save_worker_.enqueue(std::move(res), std::move(file_name));
        }
        profiler_.reset();
        has_profiler_.store(false, std::memory_order_relaxed);
        RTP_LLM_LOG_INFO("timeline profiler stopped: reached %ld/%d steps", profiled_steps_, target);
    }
}

void StepWindowProfiler::startStep() {
    // Fast path: no profiling active and no profiler to clean up — zero cost.
    if (!enabled_.load(std::memory_order_relaxed) && !has_profiler_.load(std::memory_order_relaxed)) {
        return;
    }

    if (!enabled_.load(std::memory_order_relaxed)) {
        stopProfiler("disabled");
        return;
    }

    // Handle reconfigure on the engine loop thread, preserving Kineto thread
    // affinity for stop/start.
    if (reconfigure_.exchange(false)) {
        std::lock_guard<std::mutex> lock(mu_);
        if (profiler_) {
            auto [res, file_name] = profiler_->stopAndCollect();
            if (res) {
                save_worker_.enqueue(std::move(res), std::move(file_name));
            }
            profiler_.reset();
            has_profiler_.store(false, std::memory_order_relaxed);
            RTP_LLM_LOG_INFO("timeline profiler stopped for reconfigure");
        }
        waited_steps_   = 0;
        profiled_steps_ = 0;
    }

    std::lock_guard<std::mutex> lock(mu_);
    if (profiler_) {
        return;
    }
    if (waited_steps_ < start_step_.load()) {
        waited_steps_++;
        return;
    }

    std::string prefix = trace_name_;
    if (prefix.empty()) {
        prefix = "profiler_ts" + std::to_string(autil::TimeUtility::currentTimeInMicroSeconds());
    }
    if (prefix.back() != '_') {
        prefix += "_";
    }
    prefix += "wr" + std::to_string(world_rank_) + "_";
    profiler_ = std::make_shared<TorchProfile>(prefix, default_output_dir_);
    has_profiler_.store(true, std::memory_order_relaxed);
    profiler_->start();
    profiled_steps_ = 0;
    RTP_LLM_LOG_INFO("timeline profiler started: prefix=%s start_step=%d num_steps=%d",
                     prefix.c_str(),
                     start_step_.load(),
                     num_steps_.load());
}

void StepWindowProfiler::finishStep() {
    if (!has_profiler_.load(std::memory_order_relaxed)) {
        return;
    }

    std::lock_guard<std::mutex> lock(mu_);
    if (!profiler_) {
        return;
    }

    profiled_steps_++;
    const int target = num_steps_.load();
    if (target > 0 && profiled_steps_ >= target) {
        enabled_.store(false);
        auto [res, file_name] = profiler_->stopAndCollect();
        if (res) {
            save_worker_.enqueue(std::move(res), std::move(file_name));
        }
        profiler_.reset();
        has_profiler_.store(false, std::memory_order_relaxed);
        RTP_LLM_LOG_INFO("timeline profiler stopped: reached %ld/%d steps", profiled_steps_, target);
    }
}

StepWindowProfiler::~StepWindowProfiler() {
    stopProfiler("destructor");
}

void StepWindowProfiler::stopProfiler(const char* reason) {
    std::lock_guard<std::mutex> lock(mu_);
    if (profiler_) {
        auto [res, file_name] = profiler_->stopAndCollect();
        if (res) {
            save_worker_.enqueue(std::move(res), std::move(file_name));
        }
        profiler_.reset();
        has_profiler_.store(false, std::memory_order_relaxed);
        RTP_LLM_LOG_INFO("timeline profiler stopped: reason=%s", reason);
    }
}

}  // namespace rtp_llm
