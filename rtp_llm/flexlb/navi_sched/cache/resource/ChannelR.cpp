#include <atomic>
#include <map>
#include <set>
#include <stdexcept>

#include "autil/TimeUtility.h"
#include "multi_call/interface/SearchService.h"
#include "navi/builder/GraphBuilder.h"
#include "navi/engine/Kernel.h"
#include "navi/engine/Navi.h"
#include "navi/engine/NaviUserResult.h"
#include "resource/ChannelR.h"

namespace navi_sched {
namespace cache {
namespace {
const int64_t GRAPH_LIFETIME_MS = int64_t(10) * 365 * 24 * 60 * 60 * 1000;
std::string channelId(const Node &node) {
    return node.biz + ":" + node.host + ":" + std::to_string(node.port);
}
struct Pending {
    std::shared_ptr<CommandData> command;
};
struct Session {
    Node node;
    uint64_t generation = 0;
    bool active = false;
    bool desired = true;
    navi::AsyncPipePtr pipe;
    navi::NaviUserResultPtr graph;
    std::shared_ptr<navi::NaviUserResultClosure> closure;
    std::map<uint64_t, Pending> pending;
    int64_t availableBytes = -1;
    uint64_t starts = 0;
    int64_t reconnectAtUs = 0;
};
class Completion : public navi::NaviUserResultClosure, public std::enable_shared_from_this<Completion> {
public:
    std::weak_ptr<ChannelR> channel;
    std::string id;
    uint64_t generation = 0;
    void run(navi::NaviUserResultPtr result, const std::shared_ptr<navi::ComputeScope> &) override {
        auto keepAlive = shared_from_this();
        bool eof = !result;
        while (!eof) { navi::NaviUserData data; result->nextData(data, eof); }
        int32_t naviError = 0;
        if (result) {
            auto status = result->getNaviResult();
            if (status && status->hasError()) {
                naviError = status->getErrorCode();
                NAVI_KERNEL_LOG(WARN, "cache channel [%s] ended, ec [%d]", id.c_str(), naviError);
            }
        }
        if (auto owner = channel.lock()) { owner->closed(id, generation, naviError); }
    }
};
std::shared_ptr<OperationData> copyRequest(const OperationData &source, uint64_t id) {
    auto target = std::make_shared<OperationData>();
    target->version = source.version;
    target->action = source.action;
    target->status = source.status;
    target->keyHash = source.keyHash;
    target->generation = source.generation;
    target->recordId = source.recordId;
    target->chunk = source.chunk;
    target->bytes = source.bytes;
    target->chunks = source.chunks;
    target->parentHash = source.parentHash;
    target->filePath = source.filePath;
    target->groupGeneration = source.groupGeneration;
    target->files = source.files;
    target->sourceVersion = source.sourceVersion;
    target->remainingTtlUs = source.remainingTtlUs;
    target->nodeId = source.nodeId;
    target->requestId = id;
    return target;
}
} // namespace

class ChannelR::Impl {
public:
    mutable autil::ThreadMutex mutex;
    std::weak_ptr<navi::Navi> navi;
    std::string biz;
    bool stopping = false;
    navi::AsyncPipePtr manager;
    navi::AsyncPipePtr dispatch;
    std::vector<navi::DataPtr> earlyReplies;
    navi::NaviUserResultPtr managerGraph;
    std::map<std::string, std::shared_ptr<Session>> sessions;
    uint64_t nextRequestId = 1;
    uint64_t nextGraphGeneration = 1;
    std::weak_ptr<multi_call::SearchService> search;
    std::string targetBiz;
    uint64_t listenerId = 0;
    bool watching = false;
    bool topologyDirty = false;
    void wake() {
        navi::AsyncPipePtr pipe;
        { autil::ScopedLock lock(mutex); pipe = manager; }
        if (pipe) { pipe->setDataOverride(std::make_shared<OperationData>(), true); }
    }
    void deliver(const Pending &pending, const std::shared_ptr<OperationData> &reply,
                 const CallFailure &failure = {}) {
        auto data = std::make_shared<ReplyData>();
        data->closure = pending.command->closure;
        data->index = pending.command->index;
        data->reply = reply;
        data->failure = failure;
        navi::AsyncPipePtr pipe;
        {
            autil::ScopedLock lock(mutex);
            pipe = dispatch;
            if (!pipe) { earlyReplies.push_back(data); }
        }
        if (pipe) { pipe->setData(data); }
    }
};

const std::string ChannelR::RESOURCE_ID = "navi_sched.cache.channel_r";
ChannelR::ChannelR() : navi::ExternalResource(RESOURCE_ID, navi::RS_EXTERNAL), _impl(new Impl) {}
ChannelR::~ChannelR() { stop(); }
std::shared_ptr<ChannelR> ChannelR::self() {
    return std::static_pointer_cast<ChannelR>(navi::Resource::shared_from_this());
}

bool ChannelR::start(const std::shared_ptr<navi::Navi> &navi, const std::string &biz) {
    _impl->navi = navi;
    _impl->biz = biz;
    auto graph = std::make_unique<navi::GraphDef>();
    navi::GraphBuilder builder(graph.get());
    auto local = builder.newSubGraph(biz);
    builder.subGraph(local).location(biz, 1, 0);
    builder.node(local, "channels").kernel("navi_sched.cache.channel_manager_k")
        .out("closed").asGraphOutput("closed");
    builder.node(local, "dispatch").kernel("navi_sched.cache.channel_dispatch_k")
        .out("closed").asGraphOutput("dispatch_closed");
    if (!builder.ok()) { return false; }
    navi::GraphBuilder::fillHashKey(graph.get());
    navi::ResourceMap resources;
    resources.addResource(self());
    navi::RunGraphParams params;
    params.setTimeoutMs(GRAPH_LIFETIME_MS);
    auto result = navi->runLocalGraphAsync(graph.release(), params, resources, nullptr);
    { autil::ScopedLock lock(_impl->mutex); _impl->managerGraph = result; }
    return bool(result);
}

void ChannelR::installManager(const navi::AsyncPipePtr &pipe) {
    { autil::ScopedLock lock(_impl->mutex); _impl->manager = pipe; }
    _impl->wake();
}

void ChannelR::installDispatch(const navi::AsyncPipePtr &pipe) {
    std::vector<navi::DataPtr> queued;
    {
        autil::ScopedLock lock(_impl->mutex);
        _impl->dispatch = pipe;
        queued.swap(_impl->earlyReplies);
    }
    for (const auto &data : queued) { pipe->setData(data); }
}

void ChannelR::ensure(const std::vector<Node> &nodes) {
    std::vector<navi::NaviUserResultPtr> retired;
    bool changed = false;
    {
        autil::ScopedLock lock(_impl->mutex);
        if (_impl->stopping) { return; }
        std::set<std::string> desired;
        for (const auto &node : nodes) {
            desired.insert(channelId(node));
            auto &session = _impl->sessions[channelId(node)];
            if (!session) { session = std::make_shared<Session>(); session->node = node; changed = true; }
        }
        for (auto &entry : _impl->sessions) {
            const bool next = desired.count(entry.first) != 0;
            changed = changed || entry.second->desired != next;
            entry.second->desired = next;
            if (!entry.second->desired && entry.second->graph) { retired.push_back(entry.second->graph); }
        }
    }
    for (const auto &graph : retired) { graph->abort(navi::EC_ABORT); }
    if (changed) { _impl->wake(); }
}

void ChannelR::watch(const std::shared_ptr<multi_call::SearchService> &search, const std::string &biz) {
    bool addListener = false;
    {
        autil::ScopedLock lock(_impl->mutex);
        if (_impl->stopping) { return; }
        _impl->search = search;
        if (_impl->targetBiz != biz) { _impl->targetBiz = biz; _impl->topologyDirty = true; }
        if (!_impl->watching) { _impl->watching = true; addListener = true; }
    }
    if (addListener) {
        std::weak_ptr<ChannelR> weak = self();
        const auto listener = search->addSnapshotChangeListener([weak] {
            if (auto owner = weak.lock()) {
                { autil::ScopedLock lock(owner->_impl->mutex); owner->_impl->topologyDirty = true; }
                owner->_impl->wake();
            }
        });
        bool remove = false;
        { autil::ScopedLock lock(_impl->mutex); _impl->listenerId = listener; remove = _impl->stopping; }
        if (remove) { search->removeSnapshotChangeListener(listener); }
    }
}

std::map<std::string, uint64_t> ChannelR::connectionStats() const {
    std::map<std::string, uint64_t> result;
    autil::ScopedLock lock(_impl->mutex);
    for (const auto &entry : _impl->sessions) { result.emplace(entry.first, entry.second->generation); }
    return result;
}

int64_t ChannelR::capacity(const Node &node) const {
    autil::ScopedLock lock(_impl->mutex);
    auto it = _impl->sessions.find(channelId(node));
    return it == _impl->sessions.end() ? -1 : it->second->availableBytes;
}

bool ChannelR::refresh() {
    std::shared_ptr<multi_call::SearchService> search;
    std::string targetBiz;
    {
        autil::ScopedLock lock(_impl->mutex);
        if (_impl->topologyDirty) {
            _impl->topologyDirty = false;
            search = _impl->search.lock();
            targetBiz = _impl->targetBiz;
        }
    }
    if (search && !targetBiz.empty()) {
        std::vector<Node> nodes;
        for (const auto &node : search->getBizNodeInfos(targetBiz)) {
            auto port = node.spec.ports[multi_call::MC_PROTOCOL_GRPC_STREAM];
            if (port > 0) { nodes.push_back(Node{node.spec.ip, port, targetBiz}); }
        }
        ensure(nodes);
    }
    struct Launch { std::string id; std::shared_ptr<Session> session; uint64_t generation; };
    std::vector<Launch> launches;
    {
        autil::ScopedLock lock(_impl->mutex);
        if (_impl->stopping) { return false; }
        for (auto it = _impl->sessions.begin(); it != _impl->sessions.end();) {
            auto session = it->second;
            if (!session->desired && !session->active) { it = _impl->sessions.erase(it); continue; }
            if (session->desired && !session->active &&
                session->reconnectAtUs <= autil::TimeUtility::monotonicTimeUs()) {
                session->active = true;
                session->generation = _impl->nextGraphGeneration++;
                ++session->starts;
                launches.push_back({it->first, session, session->generation});
            }
            ++it;
        }
    }
    auto navi = _impl->navi.lock();
    for (const auto &launch : launches) {
        auto graph = std::make_unique<navi::GraphDef>();
        navi::GraphBuilder builder(graph.get());
        auto local = builder.newSubGraph(_impl->biz);
        auto remote = builder.newSubGraph(launch.session->node.biz);
        builder.subGraph(local).location(_impl->biz, 1, 0);
        builder.subGraph(remote).directLocation(launch.session->node.biz,
            launch.session->node.host, launch.session->node.port);
        auto source = builder.node(local, "request").kernel("navi_sched.cache.channel_source_k")
            .attr("channel_id", launch.id).integerAttr("generation", launch.generation);
        auto service = builder.node(remote, "store").kernel("navi_sched.cache.stream_k");
        auto sink = builder.node(local, "reply").kernel("navi_sched.cache.channel_sink_k")
            .attr("channel_id", launch.id).integerAttr("generation", launch.generation);
        source.out("request").to(service.in("request"));
        service.out("reply").to(sink.in("reply"));
        sink.out("closed").asGraphOutput("closed");
        navi::GraphBuilder::fillHashKey(graph.get());
        navi::ResourceMap resources;
        resources.addResource(self());
        navi::RunGraphParams params;
        params.setTimeoutMs(GRAPH_LIFETIME_MS);
        auto closure = std::make_shared<Completion>();
        closure->channel = self();
        closure->id = launch.id;
        closure->generation = launch.generation;
        closure->waitDestruct = true;
        { autil::ScopedLock lock(_impl->mutex); launch.session->closure = closure; }
        auto result = navi && builder.ok()
            ? navi->runLocalGraphAsync(graph.release(), params, resources, closure.get()) : nullptr;
        if (!result) { closed(launch.id, launch.generation); }
        else {
            bool abort = false;
            {
                autil::ScopedLock lock(_impl->mutex);
                abort = _impl->stopping || launch.session->generation != launch.generation || !launch.session->active;
                if (!abort) { launch.session->graph = result; }
            }
            if (abort) { result->abort(navi::EC_ABORT); }
        }
    }
    autil::ScopedLock lock(_impl->mutex);
    for (const auto &entry : _impl->sessions) {
        if (entry.second->desired && !entry.second->active) { return true; }
    }
    return false;
}

bool ChannelR::install(const std::string &id, uint64_t generation, const navi::AsyncPipePtr &pipe) {
    std::vector<std::shared_ptr<CommandData>> queued;
    {
        autil::ScopedLock lock(_impl->mutex);
        auto found = _impl->sessions.find(id);
        if (_impl->stopping || found == _impl->sessions.end() || found->second->generation != generation) { return false; }
        auto &session = *found->second;
        session.pipe = pipe;
        for (const auto &entry : session.pending) { queued.push_back(entry.second.command); }
    }
    for (const auto &request : queued) { pipe->setData(request); }
    return true;
}

bool ChannelR::isPending(const std::string &id, uint64_t generation, uint64_t requestId) const {
    autil::ScopedLock lock(_impl->mutex);
    auto found = _impl->sessions.find(id);
    return found != _impl->sessions.end() && found->second->generation == generation &&
        found->second->pending.count(requestId);
}

void ChannelR::receive(const std::string &id, uint64_t generation, const std::shared_ptr<OperationData> &reply) {
    Pending pending;
    {
        autil::ScopedLock lock(_impl->mutex);
        auto found = _impl->sessions.find(id);
        if (found == _impl->sessions.end() || found->second->generation != generation) { return; }
        auto &session = *found->second;
        session.availableBytes = reply->availableBytes;
        if (reply->action == Action::CAPACITY) {
            return;
        }
        auto it = session.pending.find(reply->requestId);
        if (it == session.pending.end()) { return; }
        pending = std::move(it->second);
        session.pending.erase(it);
    }
    _impl->deliver(pending, reply);
}

void ChannelR::closed(const std::string &id, uint64_t generation, int32_t naviError) {
    std::map<uint64_t, Pending> pending;
    {
        autil::ScopedLock lock(_impl->mutex);
        auto found = _impl->sessions.find(id);
        if (found == _impl->sessions.end() || found->second->generation != generation) { return; }
        auto &session = *found->second;
        session.active = false;
        session.pipe.reset();
        session.graph.reset();
        session.closure.reset();
        session.availableBytes = -1;
        session.reconnectAtUs = autil::TimeUtility::monotonicTimeUs() + 250000;
        pending.swap(session.pending);
    }
    for (auto &entry : pending) {
        _impl->deliver(entry.second, nullptr, {CallFailureReason::STREAM_CLOSED, naviError});
    }
    _impl->wake();
}

ChannelR::Tickets ChannelR::submit(
    const std::vector<Node> &nodes, const std::vector<std::shared_ptr<OperationData>> &requests,
    const std::shared_ptr<CallClosure> &closure) {
    Tickets tickets;
    for (size_t index = 0; index < nodes.size(); ++index) {
        const auto id = channelId(nodes[index]);
        navi::AsyncPipePtr pipe;
        auto command = std::make_shared<CommandData>();
        {
            autil::ScopedLock lock(_impl->mutex);
            if (_impl->stopping) { throw std::runtime_error("cache channels are closed"); }
            auto &session = _impl->sessions[id];
            if (!session) { session = std::make_shared<Session>(); session->node = nodes[index]; }
            session->desired = true;
            const uint64_t ticket = _impl->nextRequestId++;
            command->request = copyRequest(*requests[index], ticket);
            command->closure = closure;
            command->index = index;
            session->pending.emplace(ticket, Pending{command});
            tickets.emplace_back(id, ticket);
            pipe = session->pipe;
        }
        if (pipe) { pipe->setData(command); }
    }
    _impl->wake();
    return tickets;
}

void ChannelR::cancel(const Tickets &tickets) {
    {
        autil::ScopedLock lock(_impl->mutex);
        for (const auto &ticket : tickets) {
            auto found = _impl->sessions.find(ticket.first);
            if (found != _impl->sessions.end()) { found->second->pending.erase(ticket.second); }
        }
    }
}

void ChannelR::stop() {
    std::vector<navi::NaviUserResultPtr> graphs;
    std::shared_ptr<multi_call::SearchService> search;
    uint64_t listener = 0;
    {
        autil::ScopedLock lock(_impl->mutex);
        _impl->stopping = true;
        search = _impl->search.lock();
        listener = _impl->listenerId;
        _impl->search.reset();
        _impl->listenerId = 0;
        for (const auto &entry : _impl->sessions) {
            if (entry.second->graph) { graphs.push_back(entry.second->graph); }
        }
        if (_impl->manager) { _impl->manager->setEof(); }
        if (_impl->managerGraph) { graphs.push_back(_impl->managerGraph); }
    }
    if (search && listener) { search->removeSnapshotChangeListener(listener); }
    for (const auto &graph : graphs) { graph->abort(navi::EC_ABORT); }
}

class ChannelManagerKernel : public navi::Kernel {
public:
    void def(navi::KernelDefBuilder &builder) const override {
        builder.name("navi_sched.cache.channel_manager_k").output("closed", OPERATION_TYPE_ID);
    }
    navi::ErrorCode init(navi::KernelInitContext &ctx) override {
        _wake = ctx.createAsyncPipe(navi::AS_INDEPENDENT);
        _timer = ctx.createAsyncPipe(navi::AS_INDEPENDENT);
        if (!_wake || !_timer) { return navi::EC_INIT_SUB_GRAPH; }
        _channel->installManager(_wake);
        return navi::EC_NONE;
    }
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override {
        navi::DataPtr data;
        bool eof = false;
        _wake->getData(data, eof);
        if (eof) { return ctx.setOutput(0, nullptr, true) ? navi::EC_NONE : navi::EC_ABORT; }
        _timer->getData(data, eof);
        int64_t count = 0, remaining = 0, period = 0, next = 0;
        if (_timerStarted && ctx.getPeriodicPipeActivationCount(_timer, count, remaining, period, next)
            && count > _timerCount) {
            _timerCount = count;
            _timerStarted = false;
        }
        const bool needsRetry = _channel->refresh();
        if (needsRetry && !_timerStarted) {
            if (!ctx.registerPeriodicPipe(_timer, 250, 1)) { return navi::EC_ABORT; }
            _timerStarted = true;
            _timerCount = 0;
        }
        return navi::EC_NONE;
    }
private:
    navi::AsyncPipePtr _wake, _timer;
    bool _timerStarted = false;
    int64_t _timerCount = 0;
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(ChannelR, _channel);
};

class ChannelSourceKernel : public navi::Kernel {
public:
    void def(navi::KernelDefBuilder &builder) const override {
        builder.name("navi_sched.cache.channel_source_k").output("request", OPERATION_TYPE_ID);
    }
    bool config(navi::KernelConfigContext &ctx) override {
        NAVI_JSONIZE(ctx, "channel_id", _id);
        NAVI_JSONIZE(ctx, "generation", _generation);
        return !_id.empty() && _generation;
    }
    navi::ErrorCode init(navi::KernelInitContext &ctx) override {
        _pipe = ctx.createAsyncPipe(navi::AS_INDEPENDENT);
        if (!_pipe) { return navi::EC_INIT_SUB_GRAPH; }
        // Navi starts a remote subgraph with the first outbound item. An eager
        // handshake lets the server push capacity before any business request.
        auto hello = std::make_shared<OperationData>();
        hello->action = Action::CAPACITY;
        if (_pipe->setData(hello) != navi::EC_NONE) { return navi::EC_INIT_SUB_GRAPH; }
        return _channel->install(_id, _generation, _pipe) ? navi::EC_NONE : navi::EC_INIT_SUB_GRAPH;
    }
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override {
        navi::DataPtr request;
        bool eof = false;
        if (!_pipe->getData(request, eof)) { return navi::EC_NONE; }
        if (auto command = std::dynamic_pointer_cast<CommandData>(request)) {
            if (!_channel->isPending(_id, _generation, command->request->requestId)) { return navi::EC_NONE; }
            request = command->request;
        }
        return ctx.setOutput(0, request, eof) ? navi::EC_NONE : navi::EC_ABORT;
    }
private:
    std::string _id;
    int64_t _generation = 0;
    navi::AsyncPipePtr _pipe;
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(ChannelR, _channel);
};

class ChannelSinkKernel : public navi::Kernel {
public:
    void def(navi::KernelDefBuilder &builder) const override {
        builder.name("navi_sched.cache.channel_sink_k").input("reply", OPERATION_TYPE_ID).output("closed", OPERATION_TYPE_ID);
    }
    bool config(navi::KernelConfigContext &ctx) override {
        NAVI_JSONIZE(ctx, "channel_id", _id);
        NAVI_JSONIZE(ctx, "generation", _generation);
        return !_id.empty() && _generation;
    }
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override {
        navi::DataPtr data;
        bool eof = false;
        ctx.getInput(0, data, eof);
        if (data) {
            auto reply = std::dynamic_pointer_cast<OperationData>(data);
            if (!reply) { return navi::EC_ABORT; }
            _channel->receive(_id, _generation, reply);
        }
        if (eof) { return ctx.setOutput(0, nullptr, true) ? navi::EC_NONE : navi::EC_ABORT; }
        return navi::EC_NONE;
    }
private:
    std::string _id;
    int64_t _generation = 0;
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(ChannelR, _channel);
};

class ChannelDispatchKernel : public navi::Kernel {
public:
    void def(navi::KernelDefBuilder &builder) const override {
        builder.name("navi_sched.cache.channel_dispatch_k").output("closed", OPERATION_TYPE_ID);
    }
    navi::ErrorCode init(navi::KernelInitContext &ctx) override {
        _pipe = ctx.createAsyncPipe(navi::AS_INDEPENDENT);
        if (!_pipe) { return navi::EC_INIT_SUB_GRAPH; }
        _channel->installDispatch(_pipe);
        return navi::EC_NONE;
    }
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override {
        navi::DataPtr input;
        bool eof = false;
        if (_pipe->getData(input, eof) && input) {
            auto reply = std::dynamic_pointer_cast<ReplyData>(input);
            if (!reply || !reply->closure) { return navi::EC_ABORT; }
            try { reply->dispatch(); }
            catch (...) { NAVI_KERNEL_LOG(ERROR, "cache call closure threw"); }
        }
        if (eof) { return ctx.setOutput(0, nullptr, true) ? navi::EC_NONE : navi::EC_ABORT; }
        return navi::EC_NONE;
    }
private:
    navi::AsyncPipePtr _pipe;
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(ChannelR, _channel);
};
REGISTER_RESOURCE(ChannelR);
REGISTER_KERNEL(ChannelManagerKernel);
REGISTER_KERNEL(ChannelSourceKernel);
REGISTER_KERNEL(ChannelSinkKernel);
REGISTER_KERNEL(ChannelDispatchKernel);
} // namespace cache
} // namespace navi_sched
