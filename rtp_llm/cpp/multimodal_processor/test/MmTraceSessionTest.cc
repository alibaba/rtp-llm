#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "autil/legacy/json.h"
#include "rtp_llm/cpp/engine_base/TorchProfiler.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/multimodal_processor/MmTraceSession.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalInputClass.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

namespace rtp_llm {

namespace {

using autil::legacy::AnyCast;
using autil::legacy::json::JsonArray;
using autil::legacy::json::JsonMap;
using autil::legacy::json::ParseJson;

std::shared_ptr<GenerateInput> makeTracedInput(bool gen_timeline, const std::string& trace_name) {
    auto input               = std::make_shared<GenerateInput>();
    input->request_id        = 4242;
    input->generate_config   = std::make_shared<GenerateConfig>();
    input->generate_config->gen_timeline       = gen_timeline;
    input->generate_config->profile_trace_name = trace_name;
    input->multimodal_inputs = std::vector<MultimodalInput>{MultimodalInput("test-image")};
    return input;
}

std::string makeOutputDir() {
    char tmpl[] = "/tmp/rtp-mm-trace-test-XXXXXX";
    const char* dir = mkdtemp(tmpl);
    if (dir == nullptr) {
        throw std::runtime_error("cannot create multimodal trace output dir");
    }
    return dir;
}

// Restores the process-wide output dir on scope exit so every test starts from
// a known state.
struct ScopedOutputDir {
    explicit ScopedOutputDir(const std::string& dir) {
        MmTraceSession::setDefaultOutputDir(dir);
    }
    ~ScopedOutputDir() {
        MmTraceSession::setDefaultOutputDir("");
    }
};

std::vector<std::string> traceFiles(const std::string& dir, const std::string& prefix) {
    std::vector<std::string> found;
    if (DIR* handle = opendir(dir.c_str())) {
        while (dirent* entry = readdir(handle)) {
            const std::string name = entry->d_name;
            if (name.size() > 5 && name.compare(0, prefix.size(), prefix) == 0
                && name.compare(name.size() - 5, 5, ".json") == 0) {
                found.push_back(dir + "/" + name);
            }
        }
        closedir(handle);
    }
    return found;
}

std::vector<std::string> waitForTraceFiles(const std::string&      dir,
                                            const std::string&      prefix,
                                            std::chrono::milliseconds timeout = std::chrono::milliseconds(20000)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
        auto files = traceFiles(dir, prefix);
        if (!files.empty()) {
            return files;
        }
        if (std::chrono::steady_clock::now() > deadline) {
            return {};
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

JsonArray readTraceEvents(const std::string& path) {
    std::ifstream     in(path);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (const auto* outputs = std::getenv("TEST_UNDECLARED_OUTPUTS_DIR")) {
        std::ofstream evidence(std::string(outputs) + "/" + path.substr(path.find_last_of('/') + 1));
        evidence << text;
    }
    return AnyCast<JsonArray>(AnyCast<JsonMap>(ParseJson(text)).at("traceEvents"));
}

}  // namespace

TEST(MmTraceSessionTest, InactiveWithoutConfiguredOutputDir) {
    ScopedOutputDir disabled("");
    auto input = makeTracedInput(true, "off");
    auto session = maybeStartMmTraceSession(input);
    ASSERT_NE(session, nullptr);
    EXPECT_FALSE(session->active());
}

TEST(MmTraceSessionTest, NoSessionWithoutTimelineFlagOrMultimodalInput) {
    const std::string dir = makeOutputDir();
    ScopedOutputDir scoped_dir(dir);
    EXPECT_EQ(maybeStartMmTraceSession(makeTracedInput(false, "noflag")), nullptr);
    auto text_only = makeTracedInput(true, "textonly");
    text_only->multimodal_inputs.reset();
    EXPECT_EQ(maybeStartMmTraceSession(text_only), nullptr);
}

TEST(MmTraceSessionTest, SessionSkippedWhileKinetoGateHeld) {
    const std::string dir = makeOutputDir();
    ScopedOutputDir   scoped_dir(dir);
    ASSERT_TRUE(detail::tryAcquireKinetoSession("gate-holder"));
    auto session = maybeStartMmTraceSession(makeTracedInput(true, "gateheld"));
    ASSERT_NE(session, nullptr);
    EXPECT_FALSE(session->active());
    session.reset();
    detail::releaseKinetoSession();
    // The losing session never produced a trace file.
    EXPECT_TRUE(traceFiles(dir, "gateheld").empty());
}

TEST(MmTraceSessionTest, SessionWritesRequestScopedVitTrace) {
    const std::string dir = makeOutputDir();
    ScopedOutputDir   scoped_dir(dir);
    // Trust-boundary: the trace name is sanitized before it reaches the file system.
    auto session = maybeStartMmTraceSession(makeTracedInput(true, "vit case!"));
    ASSERT_NE(session, nullptr);
    EXPECT_TRUE(session->active());
    {
        // Stand-in for the multimodal stage (download/preprocess/ViT forward).
        RTP_LLM_PROFILE_SCOPE("mm_stage_marker");
        torch::zeros({2, 3});
    }
    session.reset();  // stops profiling and enqueues the asynchronous save
    const auto files = waitForTraceFiles(dir, "vitcase_vit_r4242_");
    ASSERT_EQ(files.size(), 1u) << "expected exactly one ViT trace file in " << dir;
    size_t markers = 0, aten_ops = 0;
    for (const auto& item : readTraceEvents(files.front())) {
        const auto& event = AnyCast<JsonMap>(item);
        const auto& name  = AnyCast<std::string>(event.at("name"));
        markers += name == "mm_stage_marker";
        aten_ops += name.compare(0, 6, "aten::") == 0;
    }
    EXPECT_EQ(markers, 1u);
    EXPECT_GT(aten_ops, 0u);
}

}  // namespace rtp_llm
