#include "rtp_llm/cpp/multimodal_processor/MmTraceSession.h"

#include <utility>

#include <c10/core/impl/VirtualGuardImpl.h>
#include "autil/TimeUtility.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

namespace {
std::string& defaultOutputDirStorage() {
    static std::string dir;
    return dir;
}

bool cudaDeviceAvailable() {
#if USING_CUDA || USING_ROCM
    // PyTorch's ROCm backend also registers the CUDA device type; the guard
    // queries the device count without initializing a CUDA context.
    return c10::impl::VirtualGuardImpl(c10::DeviceType::CUDA).deviceCount() > 0;
#else
    return false;
#endif
}
}  // namespace

void MmTraceSession::setDefaultOutputDir(std::string dir) {
    defaultOutputDirStorage() = std::move(dir);
    RTP_LLM_LOG_INFO("multimodal timeline trace output dir: %s",
                     defaultOutputDirStorage().empty() ? "(disabled)" : defaultOutputDirStorage().c_str());
}

const std::string& MmTraceSession::defaultOutputDir() {
    return defaultOutputDirStorage();
}

ProfilerSaveWorker& MmTraceSession::saveWorker() {
    // Function-local static: constructed on first use, destroyed at exit.
    static ProfilerSaveWorker worker;
    return worker;
}

MmTraceSession::MmTraceSession(const std::string& trace_name, int64_t request_id): request_id_(request_id) {
    if (defaultOutputDir().empty()) {
        // Not configured (or this process does not own multimodal ingress):
        // multimodal timeline capture stays off.
        return;
    }
    const std::string safe_name = detail::sanitizeTraceName(trace_name);
    std::string       prefix    = safe_name.empty() ? "mm" : safe_name;
    prefix += "_vit_r" + std::to_string(request_id) + "_";
    profile_     = std::make_unique<TorchProfile>(prefix, defaultOutputDir());
    if (!cudaDeviceAvailable()) {
        // CPU-only process: keep the request path working (download/preprocess
        // spans) without asking Kineto to initialize CUPTI.
        profile_->setActivities({tpi::ActivityType::CPU});
    }
    begin_us_    = autil::TimeUtility::currentTimeInMicroSeconds();
    profile_->start();
    if (profile_->running()) {
        RTP_LLM_LOG_INFO("vit trace session started: prefix=%s request_id=%ld",
                         prefix.c_str(),
                         static_cast<long>(request_id_));
    } else {
        // TorchProfile::start() skipped this session (another Kineto session is
        // active, e.g. an engine step-window capture); see TorchProfiler.h.
        profile_.reset();
    }
}

MmTraceSession::~MmTraceSession() {
    if (!profile_) {
        return;
    }
    auto [result, file_name] = profile_->stopAndCollect();
    const auto cost_us       = autil::TimeUtility::currentTimeInMicroSeconds() - begin_us_;
    if (result) {
        saveWorker().enqueue(std::move(result), std::move(file_name));
        RTP_LLM_LOG_INFO("vit trace session captured: request_id=%ld cost_us=%ld (saving asynchronously)",
                         static_cast<long>(request_id_),
                         static_cast<long>(cost_us));
    } else {
        RTP_LLM_LOG_WARNING("vit trace session produced no trace: request_id=%ld cost_us=%ld",
                            static_cast<long>(request_id_),
                            static_cast<long>(cost_us));
    }
}

std::unique_ptr<MmTraceSession> maybeStartMmTraceSession(const std::shared_ptr<GenerateInput>& input) {
    if (!input || !input->generate_config || !input->generate_config->gen_timeline) {
        return nullptr;
    }
    const bool has_mm = (input->multimodal_inputs && !input->multimodal_inputs->empty()) || input->v41_inputs;
    if (!has_mm) {
        return nullptr;
    }
    return std::make_unique<MmTraceSession>(input->generate_config->profile_trace_name, input->request_id);
}

}  // namespace rtp_llm
