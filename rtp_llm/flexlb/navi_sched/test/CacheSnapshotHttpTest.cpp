#include "unittest/unittest.h"
#include "aios/navi_sched/kernel/CacheSnapshotKernel.h"
#include "aios/navi_sched/service/CacheSnapshotSource.h"
#include "aios/network/gig/multi_call/interface/SearchService.h"
#include "navi/tester/KernelTesterBuilder.h"
#include "autil/Lock.h"
#include "autil/Thread.h"
#include "autil/TimeUtility.h"
#include <arpa/inet.h>
#include <atomic>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

using namespace navi_sched;
namespace {
class CapturePipe : public navi::AsyncPipe {
public:
    CapturePipe() : AsyncPipe(nullptr, navi::AS_INDEPENDENT) {}
    navi::ErrorCode setData(const navi::DataPtr &data) override {
        autil::ScopedLock lock(condition);
        values.push_back(std::dynamic_pointer_cast<CacheSnapshotReply>(data));
        condition.broadcast();
        return reject ? navi::EC_ABORT : navi::EC_NONE;
    }
    bool wait(size_t count) {
        const auto deadline = autil::TimeUtility::monotonicTimeUs() + 5000000;
        autil::ScopedLock lock(condition);
        while (values.size() < count) {
            const auto remaining = deadline - autil::TimeUtility::monotonicTimeUs();
            if (remaining <= 0) return false;
            condition.wait(remaining);
        }
        return true;
    }
    std::vector<std::shared_ptr<CacheSnapshotReply>> values;
    autil::ThreadCond condition;
    bool reject = false;
};


// Loopback only; no KVCM/V6D discovery or production endpoint is used in tests.
class SnapshotServer {
public:
    SnapshotServer(int status = 200, std::string body = "{\"identities\":[]}",
                   int delayMs = 0, bool compact = true)
        : _status(status), _body(std::move(body)), _delayMs(delayMs), _compact(compact) {
        _fd = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (_fd < 0 || bind(_fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) ||
            listen(_fd, 16)) throw std::runtime_error("loopback server init failed");
        socklen_t size = sizeof(address);
        if (getsockname(_fd, reinterpret_cast<sockaddr *>(&address), &size))
            throw std::runtime_error("loopback server port unavailable");
        target = "127.0.0.1:" + std::to_string(ntohs(address.sin_port));
        _thread = autil::Thread::createThread([this] { serve(); }, "snapshot-test");
        if (!_thread) throw std::runtime_error("loopback server thread failed");
    }
    ~SnapshotServer() {
        _stop = true;
        _thread.reset();
        close(_fd);
    }
    std::vector<std::string> requests() {
        autil::ScopedLock lock(_mutex);
        return _requests;
    }
    std::string target;
private:
    void serve() {
        while (!_stop) {
            pollfd poller{_fd, POLLIN, 0};
            if (poll(&poller, 1, 50) <= 0) continue;
            const int fd = accept(_fd, nullptr, nullptr);
            if (fd < 0) continue;
            timeval timeout{2, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
            std::string request;
            char buffer[4096];
            while (request.size() < 16384) {
                const auto count = recv(fd, buffer, sizeof(buffer), 0);
                if (count <= 0) break;
                request.append(buffer, count);
                // Our fixed JSON request fits this bound; wait for its closing brace.
                const auto end = request.find("\r\n\r\n");
                if (end != std::string::npos && request.size() > end + 4 && request.back() == '}') break;
            }
            {
                autil::ScopedLock lock(_mutex);
                _requests.push_back(request);
            }
            if (_delayMs) usleep(_delayMs * 1000);
            const std::string type = _compact
                ? "application/vnd.navisched.resident-identities.v1+json" : "application/json";
            const auto response = "HTTP/1.1 " + std::to_string(_status) + " Test\r\nContent-Type: " + type +
                "\r\nConnection: close\r\nContent-Length: " + std::to_string(_body.size()) + "\r\n\r\n" + _body;
            size_t offset = 0;
            while (offset < response.size()) {
                const auto sent = send(fd, response.data() + offset, response.size() - offset, MSG_NOSIGNAL);
                if (sent <= 0) break;
                offset += sent;
            }
            close(fd);
        }
    }
    int _fd = -1;
    int _status;
    std::string _body;
    int _delayMs;
    bool _compact;
    std::atomic<bool> _stop{false};
    autil::ThreadPtr _thread;
    autil::ThreadMutex _mutex;
    std::vector<std::string> _requests;
};

class CacheSnapshotHttpTest : public TESTBASE {
public:
    void setUp() override {
        gig = std::make_shared<navi::GigClientR>();
        gig->_searchService = std::make_shared<multi_call::SearchService>();
        multi_call::MultiCallConfig config;
        config.connectConf["http"].threadNum = 1;
        config.miscConf.disableMetricReport = true;
        ASSERT_TRUE(gig->_searchService->init(config));
        client._gigClientR = gig.get();
    }
    std::shared_ptr<navi::GigClientR> gig;
    CacheSnapshotHttpR client;
};

TEST_F(CacheSnapshotHttpTest, realHttpPreservesWireAndAllFourNodeResults) {
    SnapshotServer server;
    auto pipe = std::make_shared<CapturePipe>();
    CacheSnapshotKernel kernel;
    kernel._httpR__ = &client;
    kernel._pipe = pipe;
    auto batch = std::make_shared<CacheSnapshotBatch>();
    batch->generation = 19;
    batch->deadlineUs = autil::TimeUtility::monotonicTimeUs() + 3000000;
    batch->maxBodyBytes = 4096;
    batch->nodes.assign(4, {server.target, "test-session"});
    kernel.start(batch);
    ASSERT_EQ(4, kernel._pending);
    ASSERT_TRUE(pipe->wait(4));
    for (const auto &reply : pipe->values) kernel.completed(reply);
    ASSERT_EQ(0, kernel._pending);
    ASSERT_EQ(4, batch->replies.size());
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_TRUE(batch->replies[i]->ok);
        ASSERT_TRUE(batch->replies[i]->compact);
        ASSERT_EQ(i, batch->replies[i]->nodeIndex);
        ASSERT_EQ("{\"identities\":[]}", batch->replies[i]->body);
    }
    // Duplicates and stale callbacks must not decrement the pending counter.
    kernel.completed(pipe->values.front());
    auto stale = std::make_shared<CacheSnapshotReply>();
    stale->generation = 18;
    kernel.completed(stale);
    ASSERT_EQ(0, kernel._pending);
    const auto requests = server.requests();
    ASSERT_EQ(4, requests.size());
    for (const auto &request : requests) {
        ASSERT_EQ(0, request.find("POST /objects/list HTTP/1.1\r\n"));
        ASSERT_NE(std::string::npos, request.find("X-Session-ID: test-session\r\n"));
        ASSERT_NE(std::string::npos, request.find("application/vnd.navisched.resident-identities.v1+json"));
        ASSERT_EQ(R"({"tier":"vineyard","metadata_keys":["navi_sched_cache"]})",
                  request.substr(request.find("\r\n\r\n") + 4));
    }
}

TEST_F(CacheSnapshotHttpTest, graphEmitsOnlyAfterAllNodesAndRejectsPartialSuccess) {
    for (bool failOne : {false, true}) {
        SnapshotServer server;
        auto resource = std::make_shared<CacheSnapshotHttpR>();
        resource->_gigClientR = gig.get();
        auto batch = std::make_shared<CacheSnapshotBatch>();
        batch->generation = 21;
        batch->deadlineUs = autil::TimeUtility::monotonicTimeUs() + 3000000;
        batch->maxBodyBytes = 4096;
        batch->nodes.assign(4, {server.target, "session"});
        if (failOne) batch->nodes.back().target = "invalid-target";
        navi::KernelTesterBuilder builder;
        auto tester = builder.resource(gig).resource(resource)
            .namedData(CACHE_SNAPSHOT_BATCH_TYPE, batch)
            .kernel(CacheSnapshotKernel::KERNEL_ID).output("snapshot").build();
        ASSERT_TRUE(tester);
        auto kernel = dynamic_cast<CacheSnapshotKernel *>(tester->getKernel());
        ASSERT_TRUE(kernel);
        navi::DataPtr output;
        bool eof = false;
        ASSERT_FALSE(tester->getOutput("snapshot", output, eof));
        const auto waitDeadline = autil::TimeUtility::monotonicTimeUs() + 3000000;
        while (kernel->_pipe->getDataItemCnt() < (failOne ? 3u : 4u) &&
               autil::TimeUtility::monotonicTimeUs() < waitDeadline) usleep(1000);
        ASSERT_EQ(failOne ? 3u : 4u, kernel->_pipe->getDataItemCnt());
        ASSERT_TRUE(tester->compute());
        ASSERT_TRUE(tester->getOutput("snapshot", output, eof));
        ASSERT_EQ(batch, output);
        ASSERT_TRUE(eof);
        ASSERT_TRUE(batch->complete);
        ASSERT_EQ(!failOne, batch->ok);
        ASSERT_EQ(failOne ? 3 : 4, server.requests().size());
        ASSERT_EQ(failOne, !batch->replies.back());
    }
}

TEST_F(CacheSnapshotHttpTest, fullNaviRuntimeFutureCompletesWithoutCallerComputeOrPollingHttp) {
    SnapshotServer server(200, "{\"identities\":[]}", 50);
    auto resource = std::make_shared<CacheSnapshotHttpR>();
    resource->_gigClientR = gig.get();
    auto unused = std::make_shared<CacheSnapshotBatch>();
    navi::KernelTesterBuilder builder;
    auto tester = builder.resource(gig).resource(resource)
        .namedData(CACHE_SNAPSHOT_BATCH_TYPE, unused)
        .kernel(CacheSnapshotKernel::KERNEL_ID).output("snapshot").build();
    ASSERT_TRUE(tester);
    NaviSchedCacheSnapshotSource source(builder._navi, builder.getTesterBizName(),
        {{server.target, "session"}}, 2000, 4096);
    auto query = source.submit();
    ASSERT_TRUE(query);
    ASSERT_FALSE(source.submit());
    ASSERT_THROW(query->result(), std::runtime_error);
    const auto deadline = autil::TimeUtility::monotonicTimeUs() + 3000000;
    while (!query->done() && autil::TimeUtility::monotonicTimeUs() < deadline) usleep(1000);
    ASSERT_TRUE(query->done());
    const auto responses = query->result();
    ASSERT_EQ(1, responses.size());
    ASSERT_TRUE(responses.front().first);
    ASSERT_EQ("{\"identities\":[]}", responses.front().second);
    ASSERT_FALSE(query->cancel());
    ASSERT_EQ(1, server.requests().size());
    // A completed query releases its slot, with a fresh generation.
    auto next = source.submit();
    ASSERT_TRUE(next);
    const auto nextDeadline = autil::TimeUtility::monotonicTimeUs() + 3000000;
    while (!next->done() && autil::TimeUtility::monotonicTimeUs() < nextDeadline) usleep(1000);
    ASSERT_TRUE(next->done());
    ASSERT_EQ(1, next->result().size());
    ASSERT_EQ(2, server.requests().size());
}

TEST_F(CacheSnapshotHttpTest, fullNaviRuntimeCancelAndShutdownFailClosed) {
    SnapshotServer server(200, "{}", 200);
    auto resource = std::make_shared<CacheSnapshotHttpR>();
    resource->_gigClientR = gig.get();
    auto unused = std::make_shared<CacheSnapshotBatch>();
    navi::KernelTesterBuilder builder;
    auto tester = builder.resource(gig).resource(resource)
        .namedData(CACHE_SNAPSHOT_BATCH_TYPE, unused)
        .kernel(CacheSnapshotKernel::KERNEL_ID).output("snapshot").build();
    ASSERT_TRUE(tester);
    NaviSchedCacheSnapshotSource source(builder._navi, builder.getTesterBizName(),
        {{server.target, "session"}}, 2000, 4096);
    auto query = source.submit();
    ASSERT_TRUE(query);
    ASSERT_TRUE(query->cancel());
    ASSERT_TRUE(query->done());
    ASSERT_THROW(query->result(), std::runtime_error);
    ASSERT_FALSE(query->cancel());
    tester.reset();
    builder._navi->stop();
    auto stopped = source.submit();
    ASSERT_TRUE(stopped);
    ASSERT_TRUE(stopped->done());
    ASSERT_THROW(stopped->result(), std::runtime_error);
}

TEST_F(CacheSnapshotHttpTest, httpConnectionConfigurationControlsTransportWithoutRetries) {
    for (bool enabled : {false, true, false}) {
        SnapshotServer server;
        auto configuredGig = std::make_shared<navi::GigClientR>();
        configuredGig->_searchService = std::make_shared<multi_call::SearchService>();
        multi_call::MultiCallConfig config;
        config.miscConf.disableMetricReport = true;
        if (enabled) config.connectConf["http"].threadNum = 1;
        ASSERT_TRUE(configuredGig->_searchService->init(config));
        CacheSnapshotHttpR resource;
        resource._gigClientR = configuredGig.get();
        auto pipe = std::make_shared<CapturePipe>();
        ASSERT_TRUE(resource.query(server.target, "session",
            autil::TimeUtility::monotonicTimeUs() + 1000000, 4096, pipe, 11, 0));
        ASSERT_TRUE(pipe->wait(1));
        pipe->values.front()->unpack();
        ASSERT_EQ(enabled, pipe->values.front()->ok);
        ASSERT_EQ(enabled ? 1u : 0u, server.requests().size());
    }
}

TEST_F(CacheSnapshotHttpTest, httpErrorOversizeAndLegacyResponses) {
    for (int mode = 0; mode < 3; ++mode) {
        SnapshotServer server(mode == 0 ? 503 : 200, "legacy-body", 0, false);
        auto pipe = std::make_shared<CapturePipe>();
        ASSERT_TRUE(client.query(server.target, "session", autil::TimeUtility::monotonicTimeUs() + 1000000,
                                 mode == 1 ? 2 : 1024, pipe, 7, 0));
        ASSERT_TRUE(pipe->wait(1));
        auto reply = pipe->values.front();
        reply->unpack();
        ASSERT_EQ(mode == 2, reply->ok);
        ASSERT_FALSE(reply->compact);
        ASSERT_EQ(mode == 2 ? "legacy-body" : "", reply->body);
        ASSERT_EQ(1, server.requests().size());
    }
}

TEST_F(CacheSnapshotHttpTest, timeoutAndClosedGraphDoNotRetry) {
    SnapshotServer server(200, "{}", 100);
    auto pipe = std::make_shared<CapturePipe>();
    pipe->reject = true;
    ASSERT_TRUE(client.query(server.target, "session", autil::TimeUtility::monotonicTimeUs() + 30000,
                             1024, pipe, 7, 0));
    ASSERT_TRUE(pipe->wait(1));
    pipe->values.front()->unpack();
    ASSERT_FALSE(pipe->values.front()->ok);
    ASSERT_EQ(1, server.requests().size());
}

TEST_F(CacheSnapshotHttpTest, disabledAndInvalidInputsSendNothing) {
    SnapshotServer server;
    auto pipe = std::make_shared<CapturePipe>();
    const auto deadline = autil::TimeUtility::monotonicTimeUs() + 1000000;
    ASSERT_FALSE(client.query(server.target, "bad\r\nheader", deadline, 1024, pipe, 1, 0));
    ASSERT_FALSE(client.query("http://127.0.0.1:1", "session", deadline, 1024, pipe, 1, 0));
    ASSERT_FALSE(client.query(server.target, "session", deadline, 0, pipe, 1, 0));
    ASSERT_FALSE(client.query(server.target, "session", deadline - 2000000, 1024, pipe, 1, 0));
    CacheSnapshotKernel kernel;
    kernel._httpR__ = &client;
    kernel._pipe = pipe;
    auto batch = std::make_shared<CacheSnapshotBatch>();
    batch->nodes.assign(4, {server.target, "session"});
    batch->deadlineUs = deadline;
    batch->maxBodyBytes = 1024;
    kernel.start(batch); // No valid generation, hence disabled.
    ASSERT_EQ(0, kernel._pending);
    ASSERT_FALSE(batch->ok);
    ASSERT_TRUE(server.requests().empty());
    ASSERT_TRUE(pipe->values.empty());
}
} // namespace
