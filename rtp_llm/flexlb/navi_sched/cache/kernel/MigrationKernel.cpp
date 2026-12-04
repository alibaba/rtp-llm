#include <algorithm>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "autil/TimeUtility.h"
#include "data/CallData.h"
#include "common/Metrics.h"
#include "multi_call/interface/SearchService.h"
#include "navi/engine/Kernel.h"
#include "navi/resource/GigClientR.h"
#include "resource/ChannelR.h"
#include "resource/MigrationR.h"
#include "resource/StoreR.h"

namespace navi_sched {
namespace cache {
namespace {
std::string endpointId(const Node &node) {
    return node.biz + ":" + node.host + ":" + std::to_string(node.port);
}

class MigrationReplyClosure : public DetailedCallClosure {
public:
    MigrationReplyClosure(const navi::AsyncPipePtr &pipe, uint64_t token) : _pipe(pipe), _token(token) {}
    void runWithFailure(size_t, const std::shared_ptr<OperationData> &reply, const CallFailure &) override {
        if (auto pipe = _pipe.lock()) {
            auto event = std::make_shared<MigrationEvent>(MigrationEvent::REPLY);
            event->token = _token; event->operation = reply;
            pipe->setData(event);
        }
    }
private:
    std::weak_ptr<navi::AsyncPipe> _pipe;
    uint64_t _token;
};

std::shared_ptr<OperationData> copyDelete(const OperationData &source, const std::string &nodeId) {
    auto request = std::make_shared<OperationData>();
    request->version = 4;
    request->sourceVersion = source.version == 4 ? source.sourceVersion : source.version;
    request->action = source.action;
    request->keyHash = source.keyHash; request->generation = source.generation;
    request->recordId = source.recordId; request->chunk = source.chunk;
    request->bytes = source.bytes; request->chunks = source.chunks;
    request->parentHash = source.parentHash; request->filePath = source.filePath;
    request->groupGeneration = source.groupGeneration; request->files = source.files;
    request->nodeId = nodeId;
    return request;
}
} // namespace

// A single resident kernel owns transfer state. RPC callbacks only post replies;
// no network wait or caller closure runs while a storage lock is held.
class MigrationKernel : public navi::Kernel {
public:
    ~MigrationKernel() override {
        if (_control && _events) { _control->uninstall(_events); }
        if (_channels) { for (const auto &entry : _rpcs) { _channels->cancel(entry.second.tickets); } }
        for (auto &request : _deletes) { finishDelete(request, false); }
        if (_store) { reportMigrationState(_store->reporter(), _store->draining(), 0, 0); }
        if (_control && !_finished) { _control->cancel(); }
    }

    void def(navi::KernelDefBuilder &builder) const override {
        builder.name("navi_sched.cache.migration_k").output("closed", "");
    }
    bool config(navi::KernelConfigContext &ctx) override {
        NAVI_JSONIZE(ctx, "target_biz", _biz);
        return !_biz.empty();
    }
    navi::ErrorCode init(navi::KernelInitContext &ctx) override {
        if (!_control->options().valid()) { return navi::EC_INIT_SUB_GRAPH; }
        _events = ctx.createAsyncPipe(navi::AS_INDEPENDENT);
        _timer = ctx.createAsyncPipe(navi::AS_INDEPENDENT);
        _search = _gig->getSearchService();
        if (!_events || !_timer || !_search || !ctx.registerPeriodicPipe(_timer, 100, -1)) {
            return navi::EC_INIT_SUB_GRAPH;
        }
        _channels->watch(_search, _biz);
        _control->install(_events);
        reportState(true);
        return navi::EC_NONE;
    }
    navi::ErrorCode compute(navi::KernelComputeContext &ctx) override {
        navi::DataPtr data;
        bool eof = false;
        _timer->getData(data, eof);
        if (eof) { return ctx.setOutput(0, nullptr, true) ? navi::EC_NONE : navi::EC_ABORT; }
        if (_control->active() && !_started) { start(); }
        for (size_t count = 0; count < 64 && _events->getData(data, eof); ++count) {
            if (eof) { return ctx.setOutput(0, nullptr, true) ? navi::EC_NONE : navi::EC_ABORT; }
            auto event = std::dynamic_pointer_cast<MigrationEvent>(data);
            if (!event) { continue; }
            if (event->kind == MigrationEvent::DELETE_REQUEST) { acceptDelete(*event); }
            else if (event->kind == MigrationEvent::REPLY) { receiveReply(event->token, event->operation); }
        }
        if (!_started) { return navi::EC_NONE; }
        expireCalls();
        if (!_deletes.empty()) { advanceDeletes(); }
        if (_deletes.empty()) {
            removeCancelledTransfers();
            if (!_finished) {
                advanceTransfers();
                fillTransfers();
                maybeFinish();
            }
        }
        reportState();
        return navi::EC_NONE;
    }

private:
    static constexpr size_t NO_TARGET = std::numeric_limits<size_t>::max();
    enum class Stage { SELECT, HAS_WAIT, RESERVE_READY, RESERVE_WAIT, PUT_READY, PUT_WAIT, CANCELLED };
    struct Peer {
        Node node;
        bool failed = false;
        size_t chunks = 0;
        size_t bytes = 0;
    };
    struct Transfer {
        StoredChunk descriptor;
        Stage stage = Stage::SELECT;
        std::vector<bool> attempted;
        size_t target = NO_TARGET;
        std::string targetInstance;
        uint64_t rpc = 0;
        bool quotaAccepted = false;
        bool existingReplica = false;
        int64_t startedUs = 0;
    };
    struct Recipient { Node node; std::string instance; };
    struct DeleteRequest {
        uint64_t id = 0;
        std::shared_ptr<OperationData> request;
        std::shared_ptr<OperationData> reply;
        std::weak_ptr<navi::AsyncPipe> output;
        std::string cursor;
        size_t pending = 0;
        bool allSent = false;
        bool failed = false;
        int64_t startedUs = 0;
    };
    struct Rpc {
        uint64_t owner = 0;
        bool deletion = false;
        size_t target = NO_TARGET;
        int64_t deadlineUs = 0;
        std::string instance;
        std::string endpoint;
        size_t bytes = 0;
        ChannelR::Tickets tickets;
    };

    const MigrationOptions &options() const { return _control->options(); }
    int64_t now() const { return autil::TimeUtility::monotonicTimeUs(); }
    void reportState(bool force = false) {
        const bool draining = _store->draining();
        if (force || !_stateReported || draining != _lastDraining
            || _lastChunks != _transfers.size() || _lastBytes != _bytes) {
            reportMigrationState(_store->reporter(), draining, _transfers.size(), _bytes);
            _stateReported = true; _lastDraining = draining;
            _lastChunks = _transfers.size(); _lastBytes = _bytes;
        }
    }
    void reportSkip(const Transfer &transfer, const std::string &outcome = "skipped") {
        ++_skipAttempts;
        if (outcome == "corrupt") { ++_failedAttempts; }
        reportMigrationTransfer(_store->reporter(), outcome, transfer.descriptor.chunk.length,
                                (now() - transfer.startedUs) / 1000.0);
    }

    void start() {
        _started = true;
        // This transition precedes every probe, so a non-draining peer reply
        // establishes a forward edge between the two instance drain events.
        _store->beginDraining();
        reportState(true);
        std::map<std::string, Node> unique;
        for (const auto &entry : _search->getBizNodeInfos(_biz)) {
            const auto port = entry.spec.ports[multi_call::MC_PROTOCOL_GRPC_STREAM];
            if (port > 0) {
                Node node{entry.spec.ip, port, _biz};
                node.availableBytes = _channels->capacity(node);
                unique.emplace(endpointId(node), node);
            }
        }
        for (const auto &entry : unique) { _peers.push_back(Peer{entry.second}); }
        std::stable_sort(_peers.begin(), _peers.end(), [](const Peer &a, const Peer &b) {
            return a.node.availableBytes > b.node.availableBytes;
        });
        if (_peers.size() > options().maxTargets) { _peers.resize(options().maxTargets); }
        ensureHealthyChannels();
        if (_peers.empty()) { _noPeers = true; finish(); }
    }

    void ensureHealthyChannels() {
        std::vector<Node> nodes;
        for (const auto &peer : _peers) { if (!peer.failed) { nodes.push_back(peer.node); } }
        _channels->ensure(nodes);
    }
    void failPeer(size_t target) {
        if (target == NO_TARGET) { return; }
        _peers[target].failed = true;
        // cancel() retires caller slots; ensure() also aborts this peer's real
        // remote graph, releasing send buffers and uncommitted session quota.
        ensureHealthyChannels();
    }

    std::shared_ptr<OperationData> operation(const Transfer &transfer, Action action) const {
        auto request = std::make_shared<OperationData>();
        const auto &saved = transfer.descriptor;
        request->version = 4; request->sourceVersion = saved.wireVersion;
        request->action = action; request->keyHash = saved.chunk.keyHash;
        request->generation = saved.chunk.generation; request->recordId = saved.chunk.chainHash;
        request->chunk = saved.chunk; request->parentHash = saved.parentHash;
        request->filePath = saved.filePath; request->groupGeneration = saved.groupGeneration;
        request->nodeId = _store->instanceId();
        if (action == Action::RESERVE || action == Action::PUT) {
            request->remainingTtlUs = std::max<int64_t>(0, saved.expiresAtUs - now());
        }
        return request;
    }

    uint64_t submit(const Node &node, const std::shared_ptr<OperationData> &request,
                    uint64_t owner, bool deletion, size_t target, const std::string &instance) {
        const auto token = _nextToken++;
        Rpc call;
        call.owner = owner; call.deletion = deletion; call.target = target; call.instance = instance;
        call.endpoint = endpointId(node); call.bytes = request->bytes.size();
        call.deadlineUs = now() + options().rpcTimeoutMs * 1000;
        _rpcs.emplace(token, std::move(call));
        try {
            _rpcs[token].tickets = _channels->submit({node}, {request},
                std::make_shared<MigrationReplyClosure>(_events, token));
        } catch (...) {
            _rpcs.erase(token);
            return 0;
        }
        return token;
    }

    void releaseTarget(Transfer &transfer) {
        if (transfer.target != NO_TARGET) {
            auto &peer = _peers[transfer.target];
            --peer.chunks; peer.bytes -= transfer.descriptor.chunk.length;
        }
        transfer.target = NO_TARGET; transfer.targetInstance.clear(); transfer.quotaAccepted = false;
    }
    void removeTransfer(std::map<uint64_t, Transfer>::iterator transfer) {
        if (transfer->second.rpc) {
            auto rpc = _rpcs.find(transfer->second.rpc);
            if (rpc != _rpcs.end()) { _channels->cancel(rpc->second.tickets); _rpcs.erase(rpc); }
        }
        _bytes -= transfer->second.descriptor.chunk.length;
        releaseTarget(transfer->second);
        _transfers.erase(transfer);
    }
    void nextTarget(Transfer &transfer, bool retirePeer) {
        if (retirePeer) { failPeer(transfer.target); }
        releaseTarget(transfer);
        transfer.rpc = 0; transfer.stage = Stage::SELECT;
    }
    bool live(const Transfer &transfer) const { return _store->hasMigrationChunk(transfer.descriptor); }

    void fillTransfers() {
        if (_finished || !_deletes.empty()) { return; }
        size_t pages = 0;
        bool added = false;
        while (_transfers.size() < options().maxChunks && pages < 8) {
            if (!_nextDescriptor) {
                if (_scanDone) { break; }
                const auto page = _store->migrationPage(_cursor, 1, 64);
                ++pages; _cursor = page.nextId; _scanDone = page.done;
                if (page.chunks.empty()) { continue; }
                _nextDescriptor = std::make_unique<StoredChunk>(page.chunks.front());
            }
            const auto length = _nextDescriptor->chunk.length;
            if (length == 0 || length > options().maxBytes || length > options().perTargetBytes) {
                ++_skipAttempts; ++_failedAttempts;
                reportMigrationTransfer(_store->reporter(), "corrupt", length, 0);
                _nextDescriptor.reset(); continue;
            }
            if (length > options().maxBytes - _bytes) { break; }
            Transfer transfer;
            transfer.descriptor = std::move(*_nextDescriptor); _nextDescriptor.reset();
            transfer.startedUs = now();
            transfer.attempted.resize(_peers.size(), false);
            _bytes += length;
            _transfers.emplace(_nextTransfer++, std::move(transfer)); added = true;
        }
        if (added) { _events->setData(std::make_shared<MigrationEvent>()); }
        if (pages == 8 && !_scanDone && _transfers.empty()) {
            _events->setData(std::make_shared<MigrationEvent>());
        }
    }

    void advanceTransfers() {
        for (auto it = _transfers.begin(); it != _transfers.end();) {
            auto current = it++;
            auto &transfer = current->second;
            if (transfer.rpc || transfer.stage == Stage::CANCELLED) { continue; }
            if (!live(transfer)) { reportSkip(transfer); removeTransfer(current); continue; }
            if (transfer.stage == Stage::SELECT) {
                size_t best = NO_TARGET;
                int64_t bestAvailable = std::numeric_limits<int64_t>::min();
                bool busy = false;
                for (size_t index = 0; index < _peers.size(); ++index) {
                    const auto &peer = _peers[index];
                    if (transfer.attempted[index] || peer.failed) { continue; }
                    if (peer.chunks >= options().perTargetChunks
                        || transfer.descriptor.chunk.length > options().perTargetBytes - peer.bytes) {
                        busy = true; continue;
                    }
                    const auto capacity = _channels->capacity(peer.node);
                    const auto available = capacity < 0 ? int64_t(-1) : capacity - static_cast<int64_t>(peer.bytes);
                    if (best == NO_TARGET || available > bestAvailable) { best = index; bestAvailable = available; }
                }
                if (best == NO_TARGET) {
                    if (busy) { continue; }
                    if (!transfer.existingReplica) { ++_failedAttempts; reportSkip(transfer); }
                    removeTransfer(current); continue;
                }
                transfer.target = best; transfer.attempted[best] = true;
                ++_peers[best].chunks; _peers[best].bytes += transfer.descriptor.chunk.length;
                transfer.stage = Stage::HAS_WAIT;
                transfer.rpc = submit(_peers[best].node, operation(transfer, Action::HAS_CHUNK),
                                      current->first, false, best, "");
            } else if (transfer.stage == Stage::RESERVE_READY) {
                auto request = operation(transfer, Action::RESERVE);
                if (!request->remainingTtlUs) { reportSkip(transfer); removeTransfer(current); continue; }
                transfer.stage = Stage::RESERVE_WAIT;
                transfer.rpc = submit(_peers[transfer.target].node, request, current->first, false,
                                      transfer.target, transfer.targetInstance);
            } else if (transfer.stage == Stage::PUT_READY) {
                auto request = operation(transfer, Action::PUT);
                const auto read = request->remainingTtlUs
                    ? _store->readMigrationChunk(transfer.descriptor, request->bytes) : StoreResult::MISS;
                if (read != StoreResult::OK) {
                    failPeer(transfer.target);
                    reportSkip(transfer, read == StoreResult::CORRUPT ? "corrupt" : "skipped");
                    removeTransfer(current); continue;
                }
                // Reading/hash verification can consume part of a short remaining TTL.
                request->remainingTtlUs = std::max<int64_t>(0, transfer.descriptor.expiresAtUs - now());
                if (!request->remainingTtlUs) { failPeer(transfer.target); reportSkip(transfer); removeTransfer(current); continue; }
                transfer.stage = Stage::PUT_WAIT;
                transfer.rpc = submit(_peers[transfer.target].node, request, current->first, false,
                                      transfer.target, transfer.targetInstance);
            }
            if (!transfer.rpc) { ++_rpcFailures; nextTarget(transfer, true); }
        }
    }

    void receiveReply(uint64_t token, const std::shared_ptr<OperationData> &reply) {
        auto found = _rpcs.find(token);
        if (found == _rpcs.end()) { return; } // Late response to a retired caller slot.
        const auto call = found->second;
        _rpcs.erase(found);
        if (call.deletion) {
            _deleteRpcBytes -= call.bytes;
            if (_deletes.empty() || _deletes.front().id != call.owner) { return; }
            auto &request = _deletes.front();
            --request.pending;
            if (!reply || reply->version != 4 || reply->status != 0 || reply->nodeId != call.instance
                || reply->action != request.request->action || reply->keyHash != request.request->keyHash) {
                request.failed = true; ++_deleteFailures;
                failPeer(call.target);
            }
            return;
        }
        auto transfer = _transfers.find(call.owner);
        if (transfer == _transfers.end()) { return; }
        transfer->second.rpc = 0;
        processTransferReply(call.owner, call.instance, reply);
    }

    void processTransferReply(uint64_t owner, const std::string &expectedInstance,
                              const std::shared_ptr<OperationData> &reply) {
        auto transfer = _transfers.find(owner);
        if (transfer == _transfers.end()) { return; }
        auto &task = transfer->second;
        task.rpc = 0;
        if (task.stage == Stage::CANCELLED) { return; }
        if (!live(task)) {
            if (task.quotaAccepted || task.stage == Stage::RESERVE_WAIT || task.stage == Stage::PUT_WAIT) { failPeer(task.target); }
            reportSkip(task); removeTransfer(transfer); return;
        }
        const bool valid = reply && reply->version == 4 && reply->sourceVersion == task.descriptor.wireVersion
            && reply->keyHash == task.descriptor.chunk.keyHash && reply->recordId == task.descriptor.chunk.chainHash
            && reply->nodeId.size() == 64 && reply->nodeId != _store->instanceId()
            && (expectedInstance.empty() || reply->nodeId == expectedInstance);
        if (!valid) { ++_rpcFailures; nextTarget(task, true); return; }
        _peers[task.target].node.availableBytes = reply->availableBytes;
        if (task.stage == Stage::HAS_WAIT) {
            if (reply->status != static_cast<uint32_t>(StoreResult::OK)
                && reply->status != static_cast<uint32_t>(StoreResult::MISS)) {
                nextTarget(task, true); return;
            }
            const auto id = endpointId(_peers[task.target].node);
            auto recipient = _recipients.find(id);
            if ((recipient != _recipients.end() && recipient->second.instance != reply->nodeId)
                || (recipient == _recipients.end() && _recipients.size() >= options().maxTargets)) {
                nextTarget(task, true); return;
            }
            // Register before a RESERVE/PUT can leave this kernel. DELETE sees
            // this whole bounded recipient set even after individual chunks finish.
            _recipients.emplace(id, Recipient{_peers[task.target].node, reply->nodeId});
            if (reply->status == 0) {
                ++_alreadyPresentAttempts;
                reportSkip(task, "already_present");
                task.existingReplica = true; nextTarget(task, false);
            } else {
                task.targetInstance = reply->nodeId; task.stage = Stage::RESERVE_READY;
            }
        } else if (task.stage == Stage::RESERVE_WAIT) {
            if (reply->status == 0) { task.quotaAccepted = true; task.stage = Stage::PUT_READY; }
            else { nextTarget(task, reply->status != static_cast<uint32_t>(StoreResult::FULL)); }
        } else if (task.stage == Stage::PUT_WAIT) {
            if (reply->status == 0 && _store->completeMigration(task.descriptor)) {
                ++_migratedChunks; _migratedBytes += task.descriptor.chunk.length;
                reportMigrationTransfer(_store->reporter(), "migrated", task.descriptor.chunk.length,
                                        (now() - task.startedUs) / 1000.0);
                removeTransfer(transfer);
            } else if (reply->status == static_cast<uint32_t>(StoreResult::FULL)) {
                // Reset this old stream to release any accepted quota, without
                // blacklisting a node that can still accept smaller chunks.
                resetCapacityRejectedPeer(task.target);
            } else { ++_rpcFailures; nextTarget(task, true); }
        }
    }

    void resetCapacityRejectedPeer(size_t target) {
        for (auto it = _rpcs.begin(); it != _rpcs.end();) {
            auto current = it++;
            if (!current->second.deletion && current->second.target == target) {
                _channels->cancel(current->second.tickets);
                auto transfer = _transfers.find(current->second.owner);
                if (transfer != _transfers.end()) {
                    transfer->second.rpc = 0;
                    if (transfer->second.stage != Stage::CANCELLED) { nextTarget(transfer->second, false); }
                }
                _rpcs.erase(current);
            }
        }
        for (auto &entry : _transfers) {
            auto &transfer = entry.second;
            if (transfer.target == target && transfer.stage != Stage::CANCELLED) { nextTarget(transfer, false); }
        }
        std::vector<Node> nodes;
        for (size_t index = 0; index < _peers.size(); ++index) {
            if (index != target && !_peers[index].failed) { nodes.push_back(_peers[index].node); }
        }
        _channels->ensure(nodes);
    }

    void expireCalls() {
        const auto time = now();
        std::vector<uint64_t> expired;
        for (const auto &entry : _rpcs) { if (entry.second.deadlineUs <= time) { expired.push_back(entry.first); } }
        for (const auto token : expired) {
            auto found = _rpcs.find(token);
            if (found == _rpcs.end()) { continue; }
            _channels->cancel(found->second.tickets);
            receiveReply(token, nullptr);
        }
    }

    void acceptDelete(const MigrationEvent &event) {
        if (!event.operation) { return; }
        DeleteRequest request;
        request.id = _nextDelete++; request.request = event.operation; request.output = event.output;
        request.startedUs = now();
        request.reply = _store->execute(*event.operation);
        _deletes.push_back(std::move(request));
        for (auto &entry : _transfers) {
            auto &transfer = entry.second;
            if (live(transfer)) { continue; }
            if (transfer.rpc) {
                auto call = _rpcs.find(transfer.rpc);
                if (call != _rpcs.end()) { _channels->cancel(call->second.tickets); _rpcs.erase(call); }
                transfer.rpc = 0;
            }
            transfer.stage = Stage::CANCELLED;
        }
    }

    void finishDelete(DeleteRequest &request, bool forwarded) {
        if (!forwarded) { request.reply->status = static_cast<uint32_t>(StoreResult::FULL); }
        if (auto pipe = request.output.lock()) { pipe->setData(request.reply); }
        reportMigrationDelete(_store->reporter(), forwarded && request.reply->status == 0,
                              (now() - request.startedUs) / 1000.0);
        _control->deleteConsumed(request.request->bytes.size());
    }

    void advanceDeletes() {
        auto &request = _deletes.front();
        while (!request.allSent && _rpcs.size() < options().maxChunks) {
            auto recipient = request.cursor.empty() ? _recipients.begin() : _recipients.upper_bound(request.cursor);
            if (recipient == _recipients.end()) { request.allSent = true; break; }
            const size_t bytes = request.request->bytes.size();
            size_t targetCalls = 0, targetBytes = 0;
            for (const auto &call : _rpcs) {
                if (call.second.endpoint == recipient->first) { ++targetCalls; targetBytes += call.second.bytes; }
            }
            if (targetCalls >= options().perTargetChunks || bytes > options().perTargetBytes - targetBytes
                || bytes > options().maxDeleteBytes - _deleteRpcBytes) { break; }
            request.cursor = recipient->first;
            size_t target = NO_TARGET;
            for (size_t index = 0; index < _peers.size(); ++index) {
                if (endpointId(_peers[index].node) == recipient->first) { target = index; break; }
            }
            auto forwarded = copyDelete(*request.request, _store->instanceId());
            const auto token = submit(recipient->second.node, forwarded, request.id, true,
                                      target, recipient->second.instance);
            if (token) { ++request.pending; _deleteRpcBytes += bytes; }
            else { request.failed = true; ++_deleteFailures; }
        }
        if (request.allSent && request.pending == 0) {
            finishDelete(request, !request.failed);
            _deletes.pop_front();
            if (!_deletes.empty()) { _events->setData(std::make_shared<MigrationEvent>()); }
        }
    }

    void removeCancelledTransfers() {
        for (auto it = _transfers.begin(); it != _transfers.end();) {
            auto current = it++;
            if (current->second.stage == Stage::CANCELLED) { reportSkip(current->second); removeTransfer(current); }
        }
    }

    void maybeFinish() {
        if (std::none_of(_peers.begin(), _peers.end(), [](const Peer &peer) { return !peer.failed; })
            && _rpcs.empty() && _deletes.empty()) {
            _noPeers = true;
            for (auto it = _transfers.begin(); it != _transfers.end();) {
                auto current = it++; reportSkip(current->second); removeTransfer(current);
            }
            _nextDescriptor.reset(); finish(); return;
        }
        if (!_scanDone || _nextDescriptor || !_transfers.empty() || !_deletes.empty() || !_rpcs.empty()) { return; }
        if (_store->pendingMigrationOperations() != 0) { return; }
        if (!_rescanned) {
            // Earlier accepted PUTs may have committed behind the first cursor.
            // Once their leases/operations settle, one final scan covers them.
            _rescanned = true; _scanDone = false; _cursor.clear();
            _events->setData(std::make_shared<MigrationEvent>()); return;
        }
        finish();
    }
    void finish() {
        if (_finished) { return; }
        _finished = true;
        reportState(true);
        _control->finish({{"finished", 1}, {"complete", !_noPeers && _failedAttempts == 0 && _deleteFailures == 0 ? 1 : 0},
            {"migrated_chunks", static_cast<int64_t>(_migratedChunks)},
            {"migrated_bytes", static_cast<int64_t>(_migratedBytes)},
            {"skip_attempts", static_cast<int64_t>(_skipAttempts)},
            {"already_present_attempts", static_cast<int64_t>(_alreadyPresentAttempts)},
            {"rpc_failures", static_cast<int64_t>(_rpcFailures)},
            {"delete_failures", static_cast<int64_t>(_deleteFailures)}, {"no_peers", _noPeers ? 1 : 0}});
    }

    navi::AsyncPipePtr _events, _timer;
    std::shared_ptr<multi_call::SearchService> _search;
    std::string _biz, _cursor;
    bool _started = false, _finished = false, _scanDone = false, _rescanned = false, _noPeers = false;
    bool _stateReported = false, _lastDraining = false;
    size_t _lastChunks = 0, _lastBytes = 0;
    uint64_t _nextToken = 1, _nextTransfer = 1, _nextDelete = 1;
    size_t _deleteRpcBytes = 0;
    size_t _bytes = 0, _migratedChunks = 0, _migratedBytes = 0, _skipAttempts = 0;
    size_t _alreadyPresentAttempts = 0, _rpcFailures = 0, _deleteFailures = 0, _failedAttempts = 0;
    std::vector<Peer> _peers;
    std::map<std::string, Recipient> _recipients;
    std::map<uint64_t, Transfer> _transfers;
    std::map<uint64_t, Rpc> _rpcs;
    std::deque<DeleteRequest> _deletes;
    std::unique_ptr<StoredChunk> _nextDescriptor;
    KERNEL_DEPEND_DECLARE();
    KERNEL_DEPEND_ON(MigrationR, _control);
    KERNEL_DEPEND_ON(StoreR, _store);
    KERNEL_DEPEND_ON(ChannelR, _channels);
    KERNEL_DEPEND_ON(navi::GigClientR, _gig);
};
REGISTER_KERNEL(MigrationKernel);
} // namespace cache
} // namespace navi_sched
