#include "aios/navi_sched/resource/CacheSnapshotHttpR.h"
#include "aios/network/gig/multi_call/interface/HttpRequest.h"
#include "aios/network/gig/multi_call/interface/HttpResponse.h"
#include "aios/network/gig/multi_call/interface/QuerySession.h"
#include "aios/network/gig/multi_call/interface/RequestGenerator.h"
#include "autil/TimeUtility.h"
#include "autil/StringUtil.h"
#include "navi/engine/NaviRegisterMacro.h"
#include <charconv>

namespace navi_sched {
namespace {
const std::string REPLY_TYPE = "navi_sched.cache_snapshot_reply";
constexpr size_t MAX_BODY_BYTES = 64 * 1024 * 1024;
const char *COMPACT_TYPE = "application/vnd.navisched.resident-identities.v1+json";

class SnapshotRequest final : public multi_call::HttpRequest {
public:
    SnapshotRequest(const std::string &target, const std::string &sessionId,
                    uint32_t timeoutMs) : HttpRequest(multi_call::HM_POST) {
        setHost(target);
        setRequestUri("/objects/list");
        setKeepAlive(true);
        setTimeout(timeoutMs);
        setRequestHeader("Content-Type", "application/json");
        setRequestHeader("Accept", COMPACT_TYPE);
        setRequestHeader("X-Session-ID", sessionId);
    }
    bool serializeBody(std::string &body) override {
        body = R"({"tier":"vineyard","metadata_keys":["navi_sched_cache"]})";
        return true;
    }
    multi_call::ResponsePtr newResponse() override {
        return std::make_shared<multi_call::HttpResponse>();
    }
};
class SnapshotGenerator final : public multi_call::RequestGenerator {
public:
    SnapshotGenerator(const std::string &target, const std::string &sessionId,
                      uint32_t timeoutMs) : RequestGenerator("navi_sched_cache_snapshot_http") {
        const auto split = target.rfind(':');
        multi_call::Spec spec;
        spec.ip = target.substr(0, split);
        spec.ports[multi_call::MC_PROTOCOL_HTTP] = std::stoi(target.substr(split + 1));
        setSpec(spec);
        setDisableRetry(true);
        setDisableProbe(true);
        _request = std::make_shared<SnapshotRequest>(target, sessionId, timeoutMs);
    }
    void generate(multi_call::PartIdTy, multi_call::PartRequestMap &requests) override {
        requests.emplace(0, _request);
    }
private:
    multi_call::RequestPtr _request;
};
struct PendingSnapshot {
    navi::AsyncPipePtr pipe;
    std::shared_ptr<CacheSnapshotReply> completion;
    multi_call::ReplyPtr reply;
};
class SnapshotClosure final : public multi_call::Closure {
public:
    explicit SnapshotClosure(std::shared_ptr<PendingSnapshot> pending)
        : _pending(std::move(pending)) {}
    void Run() override {
        std::unique_ptr<SnapshotClosure> destroy(this);
        auto &completion = *_pending->completion;
        completion.completedUs = autil::TimeUtility::monotonicTimeUs();
        completion.reply = std::move(_pending->reply);
        // A closed graph rejects the delivery; the owned response is then released.
        const auto ec = _pending->pipe->setData(_pending->completion);
        if (ec != navi::EC_NONE) {
            AUTIL_LOG(WARN, "cache snapshot completion delivery failed, ec [%d]", int(ec));
        }
    }
private:
    std::shared_ptr<PendingSnapshot> _pending;
    AUTIL_LOG_DECLARE();
};
AUTIL_LOG_SETUP(navi_sched, SnapshotClosure);
} // namespace

const std::string CacheSnapshotHttpR::RESOURCE_ID = "navi_sched.cache_snapshot_http_r";
CacheSnapshotReply::CacheSnapshotReply() : navi::Data(REPLY_TYPE) {}

void CacheSnapshotReply::unpack() {
    if (_unpacked) return;
    _unpacked = true;
    if (!reply || completedUs > deadlineUs) return;
    size_t lack = 0;
    const auto responses = reply->getResponses(lack);
    if (lack || responses.size() != 1) return;
    const auto response = std::dynamic_pointer_cast<multi_call::HttpResponse>(responses.front());
    if (!response || response->isFailed() || response->getStatusCode() != 200) return;
    size_t bytes = 0;
    const auto data = response->getBody(bytes);
    if (!data || bytes > maxBodyBytes) return;
    const char *type = response->getHeader("Content-Type");
    std::string contentType = type ? type : "";
    const auto separator = contentType.find(';');
    if (separator != std::string::npos) contentType.resize(separator);
    autil::StringUtil::trim(contentType);
    autil::StringUtil::toLowerCase(contentType);
    compact = contentType == COMPACT_TYPE;
    body.assign(data, bytes);
    ok = true;
}

bool CacheSnapshotHttpR::validTarget(const std::string &target) {
    const auto split = target.rfind(':');
    if (split == std::string::npos || !split || split + 1 == target.size() ||
        target.find_first_of(" /\r\n\t?#@") != std::string::npos ||
        target.find('\0') != std::string::npos || target.substr(0, split).find(':') != std::string::npos)
        return false;
    int port = 0;
    const auto end = target.data() + target.size();
    const auto result = std::from_chars(target.data() + split + 1, end, port);
    return result.ec == std::errc() && result.ptr == end && port > 0 && port <= 65535;
}
void CacheSnapshotHttpR::def(navi::ResourceDefBuilder &builder) const {
    builder.name(RESOURCE_ID, navi::RS_BIZ)
        .dependOn(navi::GigClientR::RESOURCE_ID, true, BIND_RESOURCE_TO(_gigClientR));
}
navi::ErrorCode CacheSnapshotHttpR::init(navi::ResourceInitContext &) {
    return _gigClientR && _gigClientR->getSearchService() ? navi::EC_NONE : navi::EC_INIT_RESOURCE;
}
bool CacheSnapshotHttpR::query(const std::string &target, const std::string &sessionId,
    int64_t deadlineUs, size_t maxBodyBytes, const navi::AsyncPipePtr &pipe,
    uint64_t generation, size_t nodeIndex) {
    const auto now = autil::TimeUtility::monotonicTimeUs();
    const auto remainingUs = deadlineUs - now;
    if (!pipe || !validTarget(target) ||
        sessionId.find_first_of("\r\n") != std::string::npos || sessionId.find('\0') != std::string::npos ||
        remainingUs < 1000 || remainingUs / 1000 > UINT32_MAX ||
        !maxBodyBytes || maxBodyBytes > MAX_BODY_BYTES || !_gigClientR)
        return false;
    const auto service = _gigClientR->getSearchService();
    if (!service) return false;
    auto pending = std::make_shared<PendingSnapshot>();
    pending->pipe = pipe;
    pending->completion = std::make_shared<CacheSnapshotReply>();
    auto &completion = *pending->completion;
    completion.generation = generation;
    completion.nodeIndex = nodeIndex;
    completion.startedUs = now;
    completion.deadlineUs = deadlineUs;
    completion.maxBodyBytes = maxBodyBytes;
    multi_call::SearchParam param;
    param.generatorVec.push_back(std::make_shared<SnapshotGenerator>(
        target, sessionId, static_cast<uint32_t>(remainingUs / 1000)));
    param.closure = new SnapshotClosure(pending);
    service->search(param, pending->reply);
    return true;
}
REGISTER_RESOURCE(CacheSnapshotHttpR);
} // namespace navi_sched
