#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "rtp_llm/cpp/engine_base/TorchProfiler.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"

namespace rtp_llm {

// Request-scoped timeline capture for the local multimodal (ViT) path.
//
// The multimodal stage runs on the RPC handler thread before the request is
// enqueued into the engine loop, so the engine-side StepWindowProfiler (whose
// window opens inside engine step callbacks) cannot see it. MmTraceSession
// brackets the whole multimodal stage (download + preprocessing + ViT forward
// + token expansion) with a TorchProfile session started and stopped on the
// RPC thread, honouring Kineto's thread-affinity rule.
//
// Activation model (all three must hold):
//   * the request sets generate_config.gen_timeline = true, and
//   * the request carries multimodal inputs, and
//   * the process owns multimodal ingress and was configured with an output
//     directory at RPC server init (setDefaultOutputDir).
//
// At most one Kineto session may be active per process at any time. Sessions
// that lose the race (e.g. an engine step-window session is capturing) are
// skipped with a warning log; the request itself is unaffected.
//
// The trace file lands in the configured directory as
//   {trace_name|mm}_vit_r{request_id}_{N}.json
// where N is the process-wide TorchProfile counter. The LLM-side step trace
// (if the same request also triggers StepWindowProfiler) is a separate file
// sharing the trace_name; pair them by request_id.
class MmTraceSession {
public:
    // Process-wide default output directory. Set once at RPC server init by the
    // process that owns multimodal ingress; empty (default) keeps the request
    // path inactive so no traces are written unless explicitly configured.
    static void setDefaultOutputDir(std::string dir);
    static const std::string& defaultOutputDir();

    // RAII: constructs and starts a TorchProfile session on the current
    // thread when active() would hold for the given request. Check active()
    // afterwards: the constructor never throws for skipped sessions.
    MmTraceSession(const std::string& trace_name, int64_t request_id);
    ~MmTraceSession();

    MmTraceSession(const MmTraceSession&)            = delete;
    MmTraceSession& operator=(const MmTraceSession&) = delete;

    // True when this instance actually records (a trace file will be produced).
    bool active() const {
        return profile_ != nullptr;
    }

private:
    // Background saver shared by every session of the process; lazily created.
    static ProfilerSaveWorker& saveWorker();

    std::unique_ptr<TorchProfile> profile_;
    int64_t                       request_id_ = 0;
    int64_t                       begin_us_   = 0;
};

// Returns an engaged session when the request asks for multimodal timeline
// capture (gen_timeline set and multimodal inputs present); nullopt otherwise.
// Defined here so every updateMultimodalFeatures call site shares one policy.
std::unique_ptr<MmTraceSession> maybeStartMmTraceSession(const std::shared_ptr<GenerateInput>& input);

}  // namespace rtp_llm
