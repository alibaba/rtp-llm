#include <gtest/gtest.h>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <future>
#include <limits>
#include <stdexcept>
#include <thread>
#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>

#include "autil/NetUtil.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PWorkerDecodeWrite.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PWorkerPrefillWrite.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PKeyUtil.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PBroadcastClient.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnector.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorAsyncContext.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorPrefill.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PSchedulerPrefillWrite.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorDecode.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferTask.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/tcp/TcpKVCacheReceiver.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/tcp/TcpKVCacheSender.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/LinearKVCacheSpec.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/cpp/model_rpc/LocalRpcServer.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace rtp_llm {
namespace {

class WriteBufferConverter: public LayerBlockConverter {
public:
    mutable std::array<std::array<std::array<uint8_t, 8>, 4>, 2> bytes{};
    size_t                                                       block_bytes = 8;

    std::vector<BlockInfo> convertIndexToBuffer(
        int layer, const std::string&, int block, int partition_count = 1, int partition_id = 0) const override {
        BlockInfo info;
        info.size_bytes = block_bytes / partition_count;
        info.addr       = bytes.at(layer).at(block).data() + info.size_bytes * partition_id;
        return {info};
    }
    std::vector<std::pair<BlockInfo, size_t>> getAllBuffers() const override {
        return {};
    }
};

class WriteCudaBufferConverter: public LayerBlockConverter {
public:
    torch::Tensor bytes = torch::zeros({2, 4, 8}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    size_t        block_bytes = 8;

    std::vector<BlockInfo> convertIndexToBuffer(
        int layer, const std::string&, int block, int partition_count = 1, int partition_id = 0) const override {
        BlockInfo info;
        info.is_cuda      = true;
        info.device_index = bytes.get_device();
        info.size_bytes   = block_bytes / partition_count;
        info.addr         = bytes[layer][block].data_ptr<uint8_t>() + info.size_bytes * partition_id;
        return {info};
    }
    std::vector<std::pair<BlockInfo, size_t>> getAllBuffers() const override {
        return {};
    }
};

class WriteTestReceiver: public transfer::IKVCacheReceiver {
public:
    transfer::TransferTaskStore             tasks;
    int                                     registrations = 0;
    int                                     fail_after    = -1;
    bool                                    start_on_recv = false;
    std::shared_ptr<transfer::TransferTask> active;
    bool                                    regMem(const BlockInfo&, uint64_t = 0) override {
        return true;
    }
    transfer::IKVCacheRecvTaskPtr recv(const transfer::RecvRequest& request) override {
        if (registrations++ == fail_after) {
            return nullptr;
        }
        auto task = tasks.addTask(request.unique_key, request.block_info, request.deadline_ms);
        if (start_on_recv && task) {
            task->startTransfer();
            active = task;
        }
        return task;
    }
    void stealTask(const std::string& key) override {
        tasks.stealTask(key);
    }
    transfer::IKVCacheRecvTaskPtr getTask(const std::string& key) override {
        return tasks.getTask(key);
    }
};

class WriteTestSender: public transfer::IKVCacheSender {
public:
    using Callback = std::function<void(transfer::TransferErrorCode, const std::string&)>;
    explicit WriteTestSender(std::shared_ptr<WriteTestReceiver> target): target_(std::move(target)) {}
    std::vector<std::pair<transfer::SendRequest, Callback>> pending;
    std::vector<std::shared_ptr<transfer::TransferTask>>    active;
    std::vector<Callback>                                   completed_callbacks;
    bool                                                    retain_completed_callbacks = false;

    bool regMem(const BlockInfo&, uint64_t = 0) override {
        return true;
    }
    void send(const transfer::SendRequest& request, Callback callback) override {
        std::lock_guard<std::mutex> lock(mutex_);
        pending.emplace_back(request, std::move(callback));
        cv_.notify_all();
    }
    size_t pendingCount() {
        std::lock_guard<std::mutex> lock(mutex_);
        return pending.size();
    }
    bool waitPending(size_t count) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(5), [&]() { return pending.size() == count; });
    }
    void begin(size_t count = 2) {
        ASSERT_TRUE(waitPending(count));
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& [request, callback] : pending) {
            auto task = target_->tasks.getTask(request.unique_key);
            ASSERT_NE(task, nullptr);
            ASSERT_TRUE(task->startTransfer());
            active.push_back(std::move(task));
        }
    }
    void finish(bool success = true, size_t count = std::numeric_limits<size_t>::max()) {
        std::lock_guard<std::mutex> lock(mutex_);
        ASSERT_EQ(active.size(), pending.size());
        count = std::min(count, pending.size());
        for (size_t i = 0; i < count; ++i) {
            auto& [request, callback] = pending[i];
            if (success) {
                for (const auto& [key, source] : request.block_info) {
                    const auto& target = active[i]->getBlockInfos().at(key);
                    ASSERT_EQ(source->blocks.size(), target->blocks.size());
                    for (size_t b = 0; b < source->blocks.size(); ++b) {
                        ASSERT_EQ(source->blocks[b].size_bytes, target->blocks[b].size_bytes);
                        std::memcpy(target->blocks[b].addr, source->blocks[b].addr, source->blocks[b].size_bytes);
                    }
                }
            }
            const auto code = success ? transfer::TransferErrorCode::OK : transfer::TransferErrorCode::UNKNOWN;
            active[i]->notifyDone(success, code, "test completion");
            callback(code, "test completion");
            if (retain_completed_callbacks) {
                completed_callbacks.push_back(std::move(callback));
            }
        }
        pending.erase(pending.begin(), pending.begin() + count);
        active.erase(active.begin(), active.begin() + count);
    }

private:
    std::mutex                         mutex_;
    std::condition_variable            cv_;
    std::shared_ptr<WriteTestReceiver> target_;
};

class BlockingWriteSender: public transfer::IKVCacheSender {
public:
    using Callback = WriteTestSender::Callback;
    bool regMem(const BlockInfo&, uint64_t = 0) override {
        return true;
    }
    void send(const transfer::SendRequest& request, Callback callback) override {
        std::unique_lock<std::mutex> lock(mutex);
        ++calls;
        requests.push_back(request);
        callbacks.push_back(std::move(callback));
        cv.notify_all();
        cv.wait_for(lock, std::chrono::seconds(5), [&]() { return released; });
        if (throw_on_send) {
            throw std::runtime_error("sender failure");
        }
    }
    bool waitEntered() {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, std::chrono::seconds(5), [&]() { return calls > 0; });
    }
    void release() {
        std::lock_guard<std::mutex> lock(mutex);
        released = true;
        cv.notify_all();
    }
    void complete() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& callback : callbacks) {
            callback(transfer::TransferErrorCode::OK, "completed");
        }
        callbacks.clear();
    }
    std::mutex                         mutex;
    std::condition_variable            cv;
    std::vector<Callback>              callbacks;
    std::vector<transfer::SendRequest> requests;
    size_t                             calls         = 0;
    bool                               released      = false;
    bool                               throw_on_send = false;
};

std::unique_ptr<P2PConnector> makeWriteDecodeConnector(const P2PConnectorWorkerConfig&             worker_config,
                                                       const std::shared_ptr<LayerBlockConverter>& converter,
                                                       const transfer::IKVCacheSenderPtr&          sender) {
    P2PConnectorConfig config;
    config.role_type                  = RoleType::DECODE;
    config.p2p_writeback_enable       = true;
    config.worker_config              = worker_config;
    auto connector                    = std::make_unique<P2PConnector>(config, converter, nullptr);
    connector->decode_                = std::make_unique<P2PConnectorDecode>(config, converter, nullptr);
    connector->decode_->write_worker_ = std::make_unique<P2PWorkerDecodeWrite>(worker_config, converter, sender);
    return connector;
}

std::unique_ptr<P2PConnector> makeWritePrefillConnector(const P2PConnectorWorkerConfig&             worker_config,
                                                        const std::shared_ptr<LayerBlockConverter>& converter,
                                                        const transfer::IKVCacheReceiverPtr&        receiver) {
    P2PConnectorConfig config;
    config.role_type            = RoleType::PREFILL;
    config.p2p_writeback_enable = true;
    config.worker_config        = worker_config;
    auto connector              = std::make_unique<P2PConnector>(config, converter, nullptr);
    connector->prefill_         = std::make_unique<P2PConnectorPrefill>(config, converter, nullptr);
    connector->prefill_->write_scheduler_ =
        std::make_unique<P2PSchedulerPrefillWrite>(config.scheduler_config, nullptr, nullptr, nullptr);
    connector->prefill_->write_worker_ = std::make_unique<P2PWorkerPrefillWrite>(worker_config, converter, receiver);
    return connector;
}

bool executeWrite(P2PConnector&                           connector,
                  const P2PConnectorBroadcastTpRequestPB& request,
                  FunctionResponsePB&                     response) {
    FunctionRequestPB function_request;
    auto*             p2p_request = function_request.mutable_p2p_request();
    *p2p_request                  = request;
    if (p2p_request->type() == QUERY_LEASE_STATUS) {
        p2p_request->set_lease_operation(WRITE);
    }
    if (connector.config_.role_type == RoleType::PREFILL) {
        switch (p2p_request->type()) {
            case WRITE:
                p2p_request->set_type(HANDLE_WRITE);
                break;
            case CANCEL_WRITE:
                p2p_request->set_type(CANCEL_HANDLE_WRITE);
                break;
            case QUERY_LEASE_STATUS:
                p2p_request->set_lease_operation(HANDLE_WRITE);
                break;
            default:
                break;
        }
    }
    std::shared_ptr<P2PSchedulerPrefillWrite::PrefillWriteRequest> registration;
    if (p2p_request->type() == HANDLE_WRITE) {
        auto&                       scheduler = connector.prefill_->write_scheduler_;
        std::lock_guard<std::mutex> lock(scheduler->requests_mutex_);
        auto&                       state = scheduler->requests_[p2p_request->unique_key()];
        if (!state) {
            state = std::make_shared<P2PSchedulerPrefillWrite::PrefillWriteRequest>(
                p2p_internal::writebackSteadyDeadline(
                    p2p_internal::writebackLocalDeadline(p2p_request->transfer_timeout_ms())));
            state->registered_workers.assign(1, false);
            state->plan_digest = p2p_request->plan_digest();
        }
        registration = state;
    }
    const bool success = connector.executeFunction(function_request, response);
    if (registration) {
        std::lock_guard<std::mutex> lock(registration->mutex);
        registration->stopped = true;
    }
    return success;
}

class P2PConnectorWriteWorkerTest: public ::testing::Test {
protected:
    void SetUp() override {
        config_.cache_config = test::cacheConfigForModule(*test::makeTestCacheTopology(2, 2, {{0}, {1}}));
        decode_connector_ = makeWriteDecodeConnector(config_, source_, sender_);
        decode_           = decode_connector_->decode_->write_worker_.get();
        ASSERT_TRUE(decode_->init());
        prefill_connector_ = makeWritePrefillConnector(config_, target_, receiver_);
        prefill_           = prefill_connector_->prefill_->write_worker_.get();
        for (int layer = 0; layer < 2; ++layer) {
            for (int block = 1; block <= 2; ++block) {
                source_->bytes[layer][block].fill(10 * layer + block);
            }
        }
    }

    P2PConnectorBroadcastTpRequestPB request() {
        P2PConnectorBroadcastTpRequestPB request;
        request.set_type(WRITE);
        request.set_unique_key("write_request");
        request.set_deadline_ms(currentTimeMs() + 60000);
        request.set_transfer_timeout_ms(60000);
        request.set_plan_digest(123);
        auto* peer = request.add_peer_workers();
        peer->set_ip("127.0.0.1");
        peer->set_cache_store_port(12345);
        for (int layer = 0; layer < 2; ++layer) {
            auto* route = request.add_routes();
            route->set_route_id(layer);
            route->set_cache_tag("group" + std::to_string(layer));
            route->set_peer_index(0);
            route->set_partition_count(1);
            route->set_slice_count(1);
            auto* blocks = route->add_layer_blocks();
            blocks->set_layer_id(layer);
            blocks->set_cache_tag(route->cache_tag());
            for (int block = 1; block <= 2; ++block) {
                blocks->add_cache_keys(100 + block);
                blocks->add_block_ids(block);
            }
        }
        return request;
    }

    P2PWorkerRoutePlan workerPlan() {
        P2PWorkerRoutePlan plan;
        plan.plan_digest = 123;
        for (int layer = 0; layer < 2; ++layer) {
            P2PWorkerRoute route;
            route.route_id  = layer;
            route.cache_tag = "group" + std::to_string(layer);
            route.dst_ip    = "127.0.0.1";
            route.dst_port  = 12345;
            auto buffer     = std::make_shared<LayerCacheBuffer>(layer, route.cache_tag);
            buffer->addBlockId(101, 1);
            buffer->addBlockId(102, 2);
            route.layer_buffers.push_back(std::move(buffer));
            plan.routes.push_back(std::move(route));
        }
        return plan;
    }

    P2PConnectorWorkerConfig              config_;
    std::shared_ptr<WriteBufferConverter> source_   = std::make_shared<WriteBufferConverter>();
    std::shared_ptr<WriteBufferConverter> target_   = std::make_shared<WriteBufferConverter>();
    std::shared_ptr<WriteTestReceiver>    receiver_ = std::make_shared<WriteTestReceiver>();
    std::shared_ptr<WriteTestSender>      sender_   = std::make_shared<WriteTestSender>(receiver_);
    P2PWorkerDecodeWrite*                 decode_   = nullptr;
    P2PWorkerPrefillWrite*                prefill_  = nullptr;
    std::unique_ptr<P2PConnector>         decode_connector_;
    std::unique_ptr<P2PConnector>         prefill_connector_;
};

struct LeaseSnapshot {
    bool sealed       = false;
    int  started_ops  = 0;
    int  finished_ops = 0;
    bool stopped      = false;
};
template<class Worker>
bool queryLease(Worker& worker, const std::string& key, LeaseSnapshot& status) {
    return worker.queryLeaseStatus(key, status.sealed, status.started_ops, status.finished_ops, status.stopped);
}
static bool awaitWrite(const std::function<bool()>& predicate, int timeout = 2000) {
    const auto deadline = currentTimeMs() + timeout;
    while (!predicate() && currentTimeMs() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return predicate();
}
template<class Worker>
bool awaitSealed(Worker& worker, const std::string& key, LeaseSnapshot& status) {
    return awaitWrite([&]() { return queryLease(worker, key, status) && status.sealed; });
}
template<class Worker>
void expireGroupTtl(Worker& worker, const std::string& key) {
    std::lock_guard<std::mutex> lock(worker.mutex_);
    const auto                  group = worker.groups_.at(key);
    std::lock_guard<std::mutex> group_lock(group->mutex);
    group->stop_at_ms = P2PNotification::nowMs() - worker.config_.p2p_cancelled_keys_ttl_ms - 1;
    worker.active_groups_.insert(key);
}

TEST_F(P2PConnectorWriteWorkerTest, FullWorkerTablesRejectNewKeysAndPreserveReplayFencesUntilExpiry) {
    config_.writeback_max_request_entries = 1;
    P2PWorkerDecodeWrite  decode(config_, source_, sender_);
    P2PWorkerPrefillWrite prefill(config_, target_, receiver_);
    ASSERT_TRUE(decode.init());
    ASSERT_TRUE(prefill.init());
    const auto deadline = currentTimeMs() + 3000;
    ASSERT_TRUE(decode.cancelWrite("first", deadline));
    ASSERT_TRUE(prefill.cancelWrite("first", deadline));
    EXPECT_FALSE(decode.cancelWrite("next", deadline));
    EXPECT_FALSE(prefill.cancelWrite("next", deadline));
    EXPECT_FALSE(decode.holdSourceResource("next", deadline, std::make_shared<KVCacheResource>()));
    EXPECT_EQ(decode.write("next", deadline, workerPlan()).code(), ErrorCode::OUTPUT_QUEUE_FULL);
    EXPECT_EQ(prefill.handleWrite("next", deadline, workerPlan()).code(), ErrorCode::OUTPUT_QUEUE_FULL);
    EXPECT_TRUE(decode.write("first", deadline, workerPlan()).hasError());
    EXPECT_TRUE(prefill.handleWrite("first", deadline, workerPlan()).hasError());

    auto check_expiry = [&](auto& worker) {
        EXPECT_TRUE(worker.cancelWrite("first", deadline));
        expireGroupTtl(worker, "first");
        worker.cleanup();
        EXPECT_TRUE(worker.cancelWrite("next", deadline));
    };
    check_expiry(decode);
    check_expiry(prefill);
}

TEST_F(P2PConnectorWriteWorkerTest, ReservedSourceIsUsedBySendTasksAndSurvivesCancellation) {
    sender_->retain_completed_callbacks     = true;
    const auto                     deadline = currentTimeMs() + 3000;
    auto                           source   = std::make_shared<KVCacheResource>();
    std::weak_ptr<KVCacheResource> weak     = source;
    auto                           group    = decode_->holdSourceResource("internal", deadline, std::move(source));
    ASSERT_NE(group, nullptr);
    EXPECT_FALSE(weak.expired());
    auto recv =
        std::async(std::launch::async, [&]() { return prefill_->handleWrite("internal", deadline, workerPlan()); });
    LeaseSnapshot status;
    ASSERT_TRUE(awaitSealed(*prefill_, "internal", status));
    auto send = std::async(std::launch::async, [&]() { return decode_->write("internal", deadline, workerPlan()); });
    sender_->begin();
    EXPECT_EQ(decode_->groups_.at("internal"), group);
    ASSERT_TRUE(decode_->cancelWrite("internal", deadline));
    ASSERT_TRUE(prefill_->cancelWrite("internal", deadline));
    EXPECT_TRUE(send.get().hasError());
    EXPECT_TRUE(recv.get().hasError());
    {
        std::lock_guard<std::mutex> lock(group->mutex);
        group->source_resource_.reset();
    }
    EXPECT_EQ(group->sourceResource(), nullptr);
    EXPECT_FALSE(weak.expired());
    sender_->finish(false, 1);
    EXPECT_FALSE(weak.expired());
    sender_->finish(false);
    ASSERT_TRUE(queryLease(*decode_, "internal", status));
    EXPECT_TRUE(status.stopped);
    ASSERT_TRUE(awaitWrite([&]() { return weak.expired(); }));
    EXPECT_EQ(sender_->completed_callbacks.size(), 2u);
}

TEST_F(P2PConnectorWriteWorkerTest, ReservedSourceCancellationFencesLateStart) {
    const auto                     deadline = currentTimeMs() + 3000;
    auto                           source   = std::make_shared<KVCacheResource>();
    std::weak_ptr<KVCacheResource> weak     = source;
    auto                           group    = decode_->holdSourceResource("internal", deadline, std::move(source));
    ASSERT_NE(group, nullptr);
    EXPECT_EQ(decode_->holdSourceResource("internal", deadline, std::make_shared<KVCacheResource>()), nullptr);
    ASSERT_TRUE(decode_->cancelWrite("internal", deadline));
    {
        std::lock_guard<std::mutex> lock(group->mutex);
        group->source_resource_.reset();
    }
    EXPECT_TRUE(weak.expired());
    EXPECT_TRUE(decode_->write("internal", deadline, workerPlan()).hasError());
    EXPECT_EQ(sender_->pendingCount(), 0u);
    LeaseSnapshot status;
    ASSERT_TRUE(queryLease(*decode_, "internal", status));
    EXPECT_TRUE(status.sealed);
    EXPECT_TRUE(status.stopped);
    EXPECT_EQ(status.started_ops, 0);
}

TEST_F(P2PConnectorWriteWorkerTest, OriginalWorkerCallsWaitForFinalTransferResults) {
    const auto        deadline = currentTimeMs() + 3000;
    std::atomic<bool> registered{false};
    auto              recv = std::async(std::launch::async, [&]() {
        return prefill_->handleWrite("internal", deadline, workerPlan(), [&]() {
            registered = true;
            return ErrorInfo::OkStatus();
        });
    });
    ASSERT_TRUE(awaitWrite([&]() { return registered.load(); }));
    EXPECT_EQ(recv.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
    auto send = std::async(std::launch::async, [&]() { return decode_->write("internal", deadline, workerPlan()); });
    sender_->begin();
    EXPECT_EQ(send.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
    sender_->finish();
    EXPECT_TRUE(recv.get().ok());
    EXPECT_TRUE(send.get().ok());
    EXPECT_EQ(source_->bytes, target_->bytes);
    LeaseSnapshot status;
    ASSERT_TRUE(queryLease(*prefill_, "internal", status));
    EXPECT_TRUE(status.stopped);
    EXPECT_EQ(status.finished_ops, 2);
}

TEST_F(P2PConnectorWriteWorkerTest, CancellationReturnsFailureBeforePhysicalStop) {
    const auto deadline = currentTimeMs() + 3000;
    auto       recv =
        std::async(std::launch::async, [&]() { return prefill_->handleWrite("internal", deadline, workerPlan()); });
    LeaseSnapshot status;
    ASSERT_TRUE(awaitSealed(*prefill_, "internal", status));
    auto send = std::async(std::launch::async, [&]() { return decode_->write("internal", deadline, workerPlan()); });
    sender_->begin();
    ASSERT_TRUE(prefill_->cancelWrite("internal", deadline));
    ASSERT_TRUE(decode_->cancelWrite("internal", deadline));
    EXPECT_TRUE(recv.get().hasError());
    EXPECT_TRUE(send.get().hasError());
    ASSERT_TRUE(queryLease(*prefill_, "internal", status));
    EXPECT_FALSE(status.stopped);
    ASSERT_TRUE(queryLease(*decode_, "internal", status));
    EXPECT_FALSE(status.stopped);
    sender_->finish(false);
    ASSERT_TRUE(queryLease(*prefill_, "internal", status));
    EXPECT_TRUE(status.stopped);
    ASSERT_TRUE(queryLease(*decode_, "internal", status));
    EXPECT_TRUE(status.stopped);
}

TEST_F(P2PConnectorWriteWorkerTest, WorkerRegistrationErrorRequiresSeparateStopQuery) {
    receiver_->start_on_recv = true;
    receiver_->fail_after    = 1;
    EXPECT_TRUE(prefill_->handleWrite("partial", currentTimeMs() + 3000, workerPlan()).hasError());
    LeaseSnapshot status;
    ASSERT_TRUE(queryLease(*prefill_, "partial", status));
    EXPECT_FALSE(status.stopped);
    EXPECT_EQ(status.started_ops, 1);
    receiver_->active->notifyDone(true);
    ASSERT_TRUE(queryLease(*prefill_, "partial", status));
    EXPECT_TRUE(status.stopped);
    EXPECT_EQ(status.finished_ops, 1);
}

TEST_F(P2PConnectorWriteWorkerTest, DeadlineReturnsFailureAndKeepsActiveLease) {
    receiver_->start_on_recv = true;
    auto plan                = workerPlan();
    plan.routes.resize(1);
    const auto deadline = currentTimeMs() + 100;
    EXPECT_TRUE(prefill_->handleWrite("expiry", deadline, plan).hasError());
    LeaseSnapshot status;
    ASSERT_TRUE(queryLease(*prefill_, "expiry", status));
    EXPECT_FALSE(status.stopped);
    EXPECT_LE(prefill_->groups_.at("expiry")->stop_at_ms, P2PNotification::nowMs());
    receiver_->active->notifyDone(true);
    ASSERT_TRUE(queryLease(*prefill_, "expiry", status));
    EXPECT_TRUE(status.stopped);
}

TEST_F(P2PConnectorWriteWorkerTest, RegistrationNotificationErrorOrExceptionCancelsPendingReceives) {
    for (const bool throws : {false, true}) {
        SCOPED_TRACE(throws);
        const std::string key   = throws ? "notification-throws" : "ready_fail";
        const auto        error = prefill_->handleWrite(key, currentTimeMs() + 3000, workerPlan(), [throws]() -> ErrorInfo {
            if (throws)
                throw std::runtime_error("registration RPC failed");
            return ErrorInfo(ErrorCode::CANCELLED, "registration callback failed");
        });
        EXPECT_TRUE(error.hasError());
        if (throws) {
            EXPECT_EQ(error.code(), ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED);
        }
        EXPECT_EQ(receiver_->tasks.getTaskCount(), 0);
        LeaseSnapshot status;
        ASSERT_TRUE(queryLease(*prefill_, key, status));
        EXPECT_TRUE(status.stopped);
        EXPECT_EQ(status.finished_ops, status.started_ops);
    }
}

TEST_F(P2PConnectorWriteWorkerTest, CompletedTasksDoNotStopUnsealedGroup) {
    const auto deadline = currentTimeMs() + 3000;
    auto       group    = std::make_shared<p2p_internal::WriteTaskGroup>(deadline);
    auto       task     = std::make_shared<transfer::TransferTask>(transfer::KeyBlockInfoMap{}, deadline);
    group->tasks.emplace("task", task);
    group->lease->onTransferStarted();
    group->watchTask("task", task);
    task->notifyDone(true);
    EXPECT_FALSE(group->lease->isStopped());
    group->lease->seal();
    EXPECT_TRUE(group->lease->isStopped());
    EXPECT_TRUE(group->waitDone().ok());
}

TEST_F(P2PConnectorWriteWorkerTest, StoppedGroupsPreserveLeaseCountsAcrossCleanup) {
    auto future = std::async(
        std::launch::async, [&]() { return prefill_->handleWrite("counts", currentTimeMs() + 3000, workerPlan()); });
    LeaseSnapshot status;
    ASSERT_TRUE(awaitSealed(*prefill_, "counts", status));
    const auto started_ops = status.started_ops;
    ASSERT_GT(started_ops, 0);
    ASSERT_TRUE(prefill_->cancelWrite("counts", currentTimeMs() + 3000));
    EXPECT_TRUE(future.get().hasError());
    for (int i = 0; i < 5; ++i) {
        prefill_->cleanup();
        ASSERT_TRUE(queryLease(*prefill_, "counts", status));
        EXPECT_TRUE(status.stopped);
        EXPECT_TRUE(status.sealed);
        EXPECT_EQ(status.started_ops, started_ops);
        EXPECT_EQ(status.finished_ops, started_ops);
    }
}

TEST_F(P2PConnectorWriteWorkerTest, BothWorkersTakeLeaseSnapshotsUnderTheTaskGroupLock) {
    const auto verify = [&](auto& worker, const std::string& key) {
        auto group = std::make_shared<p2p_internal::WriteTaskGroup>(currentTimeMs() + 3000);
        group->lease->onTransferStarted();
        group->lease->seal();
        {
            std::lock_guard<std::mutex> lock(worker.mutex_);
            worker.groups_.emplace(key, group);
        }
        std::unique_lock<std::mutex> group_lock(group->mutex);
        std::promise<void>           querying;
        auto                         entered = querying.get_future();
        LeaseSnapshot                snapshot;
        auto                         query = std::async(std::launch::async, [&] {
            querying.set_value();
            return queryLease(worker, key, snapshot);
        });
        entered.wait();
        EXPECT_EQ(query.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
        group->lease->onTransferFinished();
        group_lock.unlock();
        EXPECT_TRUE(query.get());
        EXPECT_TRUE(snapshot.sealed);
        EXPECT_TRUE(snapshot.stopped);
        EXPECT_EQ(snapshot.started_ops, 1);
        EXPECT_EQ(snapshot.finished_ops, 1);
    };
    verify(*prefill_, "prefill-locked-snapshot");
    verify(*decode_, "decode-locked-snapshot");
}

TEST_F(P2PConnectorWriteWorkerTest, StoppedGroupsReleaseTasksAndFenceLateRequestsUntilExpiry) {
    decode_->stopCleanupThread();
    const std::string key      = "completed-group";
    const auto        deadline = currentTimeMs() + 60000;
    auto              receiving =
        std::async(std::launch::async, [&] { return prefill_->handleWrite(key, deadline, workerPlan()); });
    LeaseSnapshot status;
    ASSERT_TRUE(awaitSealed(*prefill_, key, status));
    auto sending = std::async(std::launch::async, [&] { return decode_->write(key, deadline, workerPlan()); });
    sender_->begin();
    std::weak_ptr<p2p_internal::WriteTaskGroup> source_group = decode_->groups_.at(key);
    std::weak_ptr<p2p_internal::WriteTaskGroup> target_group = prefill_->groups_.at(key);
    sender_->finish();
    ASSERT_TRUE(receiving.get().ok());
    ASSERT_TRUE(sending.get().ok());
    decode_->cleanup();
    prefill_->cleanup();
    EXPECT_FALSE(source_group.expired());
    EXPECT_FALSE(target_group.expired());
    EXPECT_TRUE(decode_->write(key, deadline, workerPlan()).hasError());
    EXPECT_TRUE(prefill_->handleWrite(key, deadline, workerPlan()).hasError());
    EXPECT_EQ(decode_->holdSourceResource(key, deadline, std::make_shared<KVCacheResource>()), nullptr);
    EXPECT_EQ(receiver_->registrations, 2);
    EXPECT_EQ(sender_->pendingCount(), 0u);
    const auto verify = [&](auto& worker) {
        ASSERT_EQ(worker.groups_.size(), 1u);
        EXPECT_TRUE(worker.groups_.at(key)->tasks.empty());
        const auto stop_at_ms = worker.groups_.at(key)->stop_at_ms;
        ASSERT_TRUE(worker.cancelWrite(key, deadline + 60000));
        worker.cleanup();
        EXPECT_EQ(worker.groups_.at(key)->stop_at_ms, stop_at_ms);
        ASSERT_TRUE(queryLease(worker, key, status));
        EXPECT_TRUE(status.sealed && status.stopped);
        EXPECT_EQ(status.started_ops, 2);
        EXPECT_EQ(status.finished_ops, 2);
        expireGroupTtl(worker, key);
        worker.cleanup();
        EXPECT_TRUE(worker.groups_.empty());
        EXPECT_FALSE(queryLease(worker, key, status));
    };
    verify(*decode_);
    verify(*prefill_);
    EXPECT_TRUE(source_group.expired());
    EXPECT_TRUE(target_group.expired());
    EXPECT_TRUE(decode_->write(key, deadline, {}).ok());
    EXPECT_TRUE(prefill_->handleWrite(key, deadline, {}).ok());
}

TEST_F(P2PConnectorWriteWorkerTest, CleanupRetainsActiveGroupsAndStoppedGroupsStillHoldingSource) {
    decode_->stopCleanupThread();
    const std::string              key      = "active-group";
    const auto                     deadline = currentTimeMs() + 60000;
    auto                           resource = std::make_shared<KVCacheResource>();
    std::weak_ptr<KVCacheResource> owner    = resource;
    auto                           group    = decode_->holdSourceResource(key, deadline, std::move(resource));
    ASSERT_NE(group, nullptr);
    std::weak_ptr<p2p_internal::WriteTaskGroup> source_group = group;
    auto                                        receiving =
        std::async(std::launch::async, [&] { return prefill_->handleWrite(key, deadline, workerPlan()); });
    LeaseSnapshot status;
    ASSERT_TRUE(awaitSealed(*prefill_, key, status));
    auto sending = std::async(std::launch::async, [&] { return decode_->write(key, deadline, workerPlan()); });
    sender_->begin();
    std::weak_ptr<p2p_internal::WriteTaskGroup> target_group = prefill_->groups_.at(key);
    ASSERT_TRUE(decode_->cancelWrite(key, deadline));
    ASSERT_TRUE(prefill_->cancelWrite(key, deadline));
    EXPECT_TRUE(receiving.get().hasError());
    EXPECT_TRUE(sending.get().hasError());
    expireGroupTtl(*decode_, key);
    expireGroupTtl(*prefill_, key);
    decode_->cleanup();
    prefill_->cleanup();
    EXPECT_FALSE(source_group.expired());
    EXPECT_FALSE(target_group.expired());
    sender_->finish(false);
    decode_->cleanup();
    prefill_->cleanup();
    EXPECT_TRUE(target_group.expired());
    EXPECT_EQ(decode_->groups_.at(key), group);
    EXPECT_FALSE(owner.expired());
    group->releaseSourceResource();
    group.reset();
    decode_->cleanup();
    EXPECT_TRUE(owner.expired());
    EXPECT_TRUE(source_group.expired());
    EXPECT_TRUE(decode_->groups_.empty());
}

TEST_F(P2PConnectorWriteWorkerTest, EmptyRoutesSucceedWithFullQueue) {
    auto                 blocked = std::make_shared<BlockingWriteSender>();
    P2PWorkerDecodeWrite worker(config_, source_, blocked);
    ASSERT_TRUE(worker.init(1, 1));
    auto active = std::async(std::launch::async,
                             [&]() { return worker.write("active", currentTimeMs() + 3000, workerPlan()); });
    ASSERT_TRUE(blocked->waitEntered());
    const auto                     queued_deadline = currentTimeMs() + 3000;
    auto                           owner           = std::make_shared<KVCacheResource>();
    std::weak_ptr<KVCacheResource> weak            = owner;
    auto queued_group = worker.holdSourceResource("queued", queued_deadline, std::move(owner));
    ASSERT_NE(queued_group, nullptr);
    auto queued =
        std::async(std::launch::async, [&]() { return worker.write("queued", queued_deadline, workerPlan()); });
    LeaseSnapshot status;
    ASSERT_TRUE(awaitWrite([&]() { return queryLease(worker, "queued", status); }));
    ASSERT_TRUE(awaitWrite([&]() { return worker.sender_pool_->getItemCount() == 1; }));
    EXPECT_TRUE(worker.write("empty", currentTimeMs() + 3000, P2PWorkerRoutePlan{}).ok());
    ASSERT_TRUE(queryLease(worker, "empty", status));
    EXPECT_TRUE(status.stopped);
    EXPECT_TRUE(worker.write("full", currentTimeMs() + 3000, workerPlan()).hasError());
    worker.cancelWrite("active", currentTimeMs() + 3000);
    worker.cancelWrite("queued", queued_deadline);
    ASSERT_TRUE(queryLease(worker, "queued", status));
    EXPECT_TRUE(status.stopped);
    {
        std::lock_guard<std::mutex> lock(queued_group->mutex);
        queued_group->source_resource_.reset();
    }
    EXPECT_TRUE(weak.expired());
    blocked->release();
    blocked->complete();
    EXPECT_TRUE(active.get().hasError());
    EXPECT_TRUE(queued.get().hasError());
}

TEST(WritebackStepTrackerTest, WaitCanBeCancelledOrTimeOutBeforePublication) {
    using namespace p2p_internal;
    WritebackStepTracker tracker;
    WriteTaskGroup       cancelled(currentTimeMs() + 10000);
    auto                 result = std::async(std::launch::async, [&] { return tracker.wait(2, cancelled); });
    EXPECT_EQ(result.wait_for(std::chrono::milliseconds(10)), std::future_status::timeout);
    cancelled.cancel();
    EXPECT_EQ(result.get().code(), ErrorCode::CANCELLED);

    WriteTaskGroup expired(currentTimeMs() + 10);
    EXPECT_EQ(tracker.wait(2, expired).code(), ErrorCode::GENERATE_TIMEOUT);
    WriteTaskGroup fresh(currentTimeMs() + 10000);
    EXPECT_EQ(tracker.wait(0, fresh).code(), ErrorCode::INVALID_PARAMS);
    tracker.publish(3, {});
    EXPECT_TRUE(tracker.wait(2, fresh).ok());
}

TEST_F(P2PConnectorWriteWorkerTest, QueuedSendUsesRemainingTransferBudget) {
    auto                 sender = std::make_shared<BlockingWriteSender>();
    P2PWorkerDecodeWrite worker(config_, source_, sender);
    ASSERT_TRUE(worker.init(1, 1));
    const auto deadline = currentTimeMs() + 3000;
    auto active = std::async(std::launch::async, [&]() { return worker.write("active", deadline, workerPlan()); });
    ASSERT_TRUE(sender->waitEntered());
    auto queued = std::async(std::launch::async, [&]() { return worker.write("queued", deadline, workerPlan()); });
    ASSERT_TRUE(awaitWrite([&]() { return worker.sender_pool_->getItemCount() == 1; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    worker.cancelWrite("active", deadline);
    const auto resumed_ms = currentTimeMs();
    const auto remaining  = worker.groups_.at("queued")->stop_at_ms - P2PNotification::nowMs();
    sender->release();
    worker.sender_pool_->stop(autil::ThreadPoolBase::STOP_AFTER_QUEUE_EMPTY);
    ASSERT_EQ(sender->requests.size(), 3u);
    for (size_t i = 1; i < sender->requests.size(); ++i) {
        EXPECT_GE(sender->requests[i].deadline_ms, resumed_ms + sender->requests[i].timeout_ms);
        EXPECT_LE(sender->requests[i].deadline_ms, currentTimeMs() + sender->requests[i].timeout_ms);
        EXPECT_GT(sender->requests[i].timeout_ms, 0);
        EXPECT_LE(sender->requests[i].timeout_ms, remaining);
    }
    sender->complete();
    EXPECT_TRUE(active.get().hasError());
    EXPECT_TRUE(queued.get().ok());
}

TEST_F(P2PConnectorWriteWorkerTest, QueuedDeadlineExpiresWithoutSendingOrExtendingDeadline) {
    auto                 sender = std::make_shared<BlockingWriteSender>();
    P2PWorkerDecodeWrite worker(config_, source_, sender);
    ASSERT_TRUE(worker.init(1, 1));
    worker.stopCleanupThread();
    const auto active_deadline = currentTimeMs() + 3000;
    auto       active =
        std::async(std::launch::async, [&]() { return worker.write("active", active_deadline, workerPlan()); });
    ASSERT_TRUE(sender->waitEntered());
    const auto expected_stop_at = P2PNotification::nowMs() + 80;
    const auto deadline         = currentTimeMs() + 80;
    auto queued = std::async(std::launch::async, [&]() { return worker.write("expired", deadline, workerPlan()); });
    EXPECT_EQ(queued.get().code(), ErrorCode::GENERATE_TIMEOUT);
    worker.cancelWrite("active", active_deadline);
    sender->release();
    worker.sender_pool_->stop(autil::ThreadPoolBase::STOP_AFTER_QUEUE_EMPTY);
    EXPECT_EQ(sender->calls, 1u);
    sender->complete();
    EXPECT_TRUE(active.get().hasError());
    LeaseSnapshot status;
    ASSERT_TRUE(queryLease(worker, "expired", status));
    EXPECT_TRUE(status.stopped);
    EXPECT_LE(worker.groups_.at("expired")->stop_at_ms, expected_stop_at + 20);
}

TEST_F(P2PConnectorWriteWorkerTest, SenderExceptionCancelsRemainingUnits) {
    auto sender           = std::make_shared<BlockingWriteSender>();
    sender->throw_on_send = true;
    sender->release();
    P2PWorkerDecodeWrite worker(config_, source_, sender);
    ASSERT_TRUE(worker.init(1, 1));
    EXPECT_TRUE(worker.write("throws", currentTimeMs() + 3000, workerPlan()).hasError());
    worker.sender_pool_->stop(autil::ThreadPoolBase::STOP_AFTER_QUEUE_EMPTY);
    EXPECT_EQ(sender->calls, 1u);
    LeaseSnapshot status;
    ASSERT_TRUE(queryLease(worker, "throws", status));
    EXPECT_TRUE(status.stopped);
    EXPECT_EQ(status.started_ops, 2);
    EXPECT_EQ(status.finished_ops, 2);
}

TEST_F(P2PConnectorWriteWorkerTest, DuplicateStartCannotReplaceRegisteredBuffers) {
    const auto deadline = currentTimeMs() + 3000;
    auto       first =
        std::async(std::launch::async, [&]() { return prefill_->handleWrite("duplicate", deadline, workerPlan()); });
    LeaseSnapshot status;
    ASSERT_TRUE(awaitSealed(*prefill_, "duplicate", status));
    EXPECT_TRUE(prefill_->handleWrite("duplicate", deadline, workerPlan()).hasError());
    EXPECT_EQ(receiver_->registrations, 2);
    prefill_->cancelWrite("duplicate", deadline);
    EXPECT_TRUE(first.get().hasError());
}

TEST_F(P2PConnectorWriteWorkerTest, FailedDataTransferReturnsOriginalError) {
    const auto deadline = currentTimeMs() + 3000;
    auto       recv =
        std::async(std::launch::async, [&]() { return prefill_->handleWrite("failure", deadline, workerPlan()); });
    LeaseSnapshot status;
    ASSERT_TRUE(awaitSealed(*prefill_, "failure", status));
    auto send = std::async(std::launch::async, [&]() { return decode_->write("failure", deadline, workerPlan()); });
    sender_->begin();
    sender_->finish(false);
    EXPECT_TRUE(recv.get().hasError());
    EXPECT_TRUE(send.get().hasError());
    ASSERT_TRUE(queryLease(*decode_, "failure", status));
    EXPECT_TRUE(status.stopped);
}

TEST_F(P2PConnectorWriteWorkerTest, InvalidInternalRoutesHaveNoTransferSideEffects) {
    const std::vector<std::function<void(P2PWorkerRoutePlan&)>> corruptions = {
        [](P2PWorkerRoutePlan& plan) { plan.routes[1].route_id = 0; },
        [](P2PWorkerRoutePlan& plan) { plan.routes[1].layer_buffers[0].reset(); },
        [](P2PWorkerRoutePlan& plan) { plan.routes[1].cache_tag = "unknown"; },
        [](P2PWorkerRoutePlan& plan) { plan.routes[1].layer_buffers[0]->addBlockId(102, -1); },
        [](P2PWorkerRoutePlan& plan) { plan.routes[1].partition.count = 0; },
    };
    for (size_t i = 0; i < corruptions.size(); ++i) {
        SCOPED_TRACE(i);
        auto plan = workerPlan();
        corruptions[i](plan);
        const auto deadline = currentTimeMs() + 60000;
        EXPECT_TRUE(prefill_->handleWrite("invalid", deadline, plan).hasError());
        EXPECT_TRUE(decode_->write("invalid", deadline, plan).hasError());
        LeaseSnapshot status;
        EXPECT_FALSE(queryLease(*prefill_, "invalid", status));
        EXPECT_FALSE(queryLease(*decode_, "invalid", status));
    }
    EXPECT_EQ(receiver_->registrations, 0);
    EXPECT_EQ(sender_->pendingCount(), 0);
}

TEST_F(P2PConnectorWriteWorkerTest, WriteKeysConfigAndUnknownTypes) {
    const auto read_key  = P2PKeyUtil::makeRouteLayerKey("request", 0, "group0", 1, 123);
    const auto write_key = P2PKeyUtil::makeWriteBackRouteLayerKey("request", 0, "group0", 1, 123);
    EXPECT_NE(read_key, write_key);
    EXPECT_NE(write_key, P2PKeyUtil::makeWriteBackRouteLayerKey("request", 0, "group0", 1, 124));

    CacheStoreConfig cache_config;
    cache_config.p2p_writeback_enable        = true;
    cache_config.p2p_writeback_max_kv_ratio  = 0.25;
    PDSepConfig pd_config;
    pd_config.load_cache_timeout_ms          = 173;
    auto config = P2PConnectorConfig::create(RuntimeConfig{}, cache_config, ParallelismConfig{}, pd_config, 2, 0);
    EXPECT_TRUE(config.p2p_writeback_enable);
    EXPECT_DOUBLE_EQ(config.scheduler_config.p2p_writeback_max_kv_ratio, 0.25);
    EXPECT_EQ(config.scheduler_config.load_cache_timeout_ms, 173);

    auto               req = request();
    FunctionResponsePB response;
    for (const auto type : {QUERY_LEASE_STATUS, static_cast<P2PConnectorBroadcastType>(99)}) {
        req.set_type(type);
        EXPECT_FALSE(executeWrite(*prefill_connector_, req, response));
        EXPECT_FALSE(executeWrite(*decode_connector_, req, response));
    }
    EXPECT_EQ(receiver_->registrations, 0);
    EXPECT_EQ(sender_->pendingCount(), 0);
}

TEST_F(P2PConnectorWriteWorkerTest, InvalidMetadataOverlapsAndSenderPeersAreRejectedBeforeTransfer) {
    using Request = P2PConnectorBroadcastTpRequestPB;
    const std::vector<std::function<void(Request&)>> both_corruptions = {
        [](Request& req) { req.mutable_routes(1)->set_route_id(0); },
        [](Request& req) { req.mutable_routes(1)->mutable_layer_blocks(0)->set_layer_id(9); },
        [](Request& req) { req.mutable_routes(1)->mutable_layer_blocks(0)->set_cache_tag("unknown"); },
        [](Request& req) { req.mutable_routes(1)->mutable_layer_blocks(0)->clear_block_ids(); },
        [](Request& req) { req.mutable_routes(1)->mutable_layer_blocks(0)->set_cache_keys(1, 101); },
        [](Request& req) { req.mutable_routes(1)->mutable_layer_blocks(0)->set_block_ids(0, 9); },
        [](Request& req) { req.mutable_routes(1)->mutable_layer_blocks(0)->set_block_ids(0, 0); },
        [](Request& req) { req.mutable_routes(1)->set_slice_count(2); },
        [](Request& req) { req.mutable_routes(1)->set_partition_count(0); },
        [](Request& req) {
            req.mutable_routes(0)->set_partition_count(2);
            req.mutable_routes(0)->set_partition_id(2);
        },
        [](Request& req) {
            req.set_deadline_ms(currentTimeMs() - 1);
            req.set_transfer_timeout_ms(0);
        },
        [](Request& req) { req.mutable_routes(1)->set_slice_mode(99); },
        [](Request& req) { req.mutable_routes(1)->clear_layer_blocks(); },
        [](Request& req) {
            req.mutable_routes(1)->mutable_layer_blocks(0)->set_block_ids(0, std::numeric_limits<uint32_t>::max());
        },
        [](Request& req) {
            req.mutable_routes(1)->mutable_layer_blocks(0)->set_layer_id(std::numeric_limits<uint32_t>::max());
        },
    };
    for (size_t i = 0; i < both_corruptions.size(); ++i) {
        SCOPED_TRACE("metadata:" + std::to_string(i));
        auto req = request();
        req.set_unique_key("invalid_metadata_" + std::to_string(i));
        both_corruptions[i](req);
        FunctionResponsePB response;
        EXPECT_FALSE(executeWrite(*prefill_connector_, req, response));
        EXPECT_FALSE(executeWrite(*decode_connector_, req, response));
        EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
    }
    for (const int partition_count : {1, 2}) {
        SCOPED_TRACE("overlap:" + std::to_string(partition_count));
        auto req = request();
        req.set_unique_key("overlap_" + std::to_string(partition_count));
        req.mutable_routes(0)->set_partition_count(partition_count);
        auto* duplicate = req.add_routes();
        duplicate->CopyFrom(req.routes(0));
        duplicate->set_route_id(2);
        FunctionResponsePB response;
        EXPECT_FALSE(executeWrite(*prefill_connector_, req, response));
        EXPECT_NE(response.p2p_response().error_message().find("overlap"), std::string::npos);
    }
    const std::vector<std::function<void(Request&)>> sender_corruptions = {
        [](Request& req) { req.mutable_routes(1)->set_peer_index(1); },
        [](Request& req) { req.mutable_peer_workers(0)->clear_ip(); },
        [](Request& req) { req.mutable_peer_workers(0)->set_cache_store_port(65536); },
    };
    for (size_t i = 0; i < sender_corruptions.size(); ++i) {
        SCOPED_TRACE("sender_peer:" + std::to_string(i));
        auto req = request();
        req.set_unique_key("invalid_sender_peer_" + std::to_string(i));
        sender_corruptions[i](req);
        FunctionResponsePB response;
        EXPECT_FALSE(executeWrite(*decode_connector_, req, response));
        EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
        if (i == 0) {
            EXPECT_NE(response.p2p_response().error_message().find("peer index"), std::string::npos);
        }
        LeaseSnapshot status;
        ASSERT_TRUE(queryLease(*decode_, req.unique_key(), status));
        EXPECT_TRUE(status.stopped);
        // Rejected write fences any late valid retry for the same unique_key.
        auto retry = request();
        retry.set_unique_key(req.unique_key());
        EXPECT_FALSE(executeWrite(*decode_connector_, retry, response));
        EXPECT_NE(response.p2p_response().error_message().find("cancelled"), std::string::npos);
    }
    EXPECT_EQ(receiver_->registrations, 0);
    EXPECT_EQ(sender_->pendingCount(), 0u);
}

TEST_F(P2PConnectorWriteWorkerTest, LinearPartitionsAreRejectedBeforeTransfer) {
    LinearAttentionConfig linear;
    linear.linear_num_key_heads   = 2;
    linear.linear_num_value_heads = 2;
    linear.linear_key_head_dim    = 2;
    linear.linear_value_head_dim  = 2;
    linear.linear_conv_kernel_dim = 2;
    linear.ssm_state_dtype        = DataType::TYPE_FP32;
    linear.conv_state_dtype       = DataType::TYPE_FP16;
    ParallelismConfig parallelism;
    parallelism.tp_size = 1;
    KVCacheSpecDesc desc;
    desc.tag        = "group0";
    desc.cache_type = KVCacheSpecType::LinearAttention;
    desc.dtype      = DataType::TYPE_FP16;
    SpecBuildContext context;
    context.seq_size_per_block      = 4;
    context.linear_attention_config = &linear;
    context.parallelism_config      = &parallelism;
    auto groups                     = config_.cache_config->moduleTopology(0).groups();
    groups[0].spec                  = LinearKVCacheSpec::build(desc, context);
    groups[0].policy                = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    config_.cache_config            = test::cacheConfigForModule(
        *CacheTopology::create(std::move(groups), config_.cache_config->moduleTopology(0).layers()));
    auto source                     = makeWriteDecodeConnector(config_, source_, sender_);
    auto target                     = makeWritePrefillConnector(config_, target_, receiver_);
    ASSERT_TRUE(source->decode_->write_worker_->init());
    auto request_pb = request();
    request_pb.mutable_routes(0)->set_partition_count(2);
    FunctionResponsePB response;
    EXPECT_FALSE(executeWrite(*target, request_pb, response));
    EXPECT_NE(response.p2p_response().error_message().find("LINEAR asymmetric TP"), std::string::npos);
    EXPECT_FALSE(executeWrite(*source, request_pb, response));
    EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_EQ(receiver_->registrations, 0);
    EXPECT_EQ(sender_->pendingCount(), 0u);
}

TEST_F(P2PConnectorWriteWorkerTest, DisjointDestinationPartitionsAreAccepted) {
    auto request_pb = request();
    request_pb.set_deadline_ms(currentTimeMs() + 3000);
    request_pb.mutable_routes(0)->set_partition_count(2);
    auto* other = request_pb.add_routes();
    other->CopyFrom(request_pb.routes(0));
    other->set_route_id(2);
    other->set_partition_id(1);
    auto          receive = std::async(std::launch::async, [&]() {
        FunctionResponsePB response;
        return executeWrite(*prefill_connector_, request_pb, response);
    });
    LeaseSnapshot status;
    ASSERT_TRUE(awaitSealed(*prefill_, request_pb.unique_key(), status));
    auto send = std::async(std::launch::async, [&]() {
        FunctionResponsePB response;
        return executeWrite(*decode_connector_, request_pb, response);
    });
    sender_->begin(3);
    sender_->finish();
    EXPECT_TRUE(receive.get());
    EXPECT_TRUE(send.get());
    EXPECT_EQ(receiver_->registrations, 3);
    EXPECT_EQ(source_->bytes, target_->bytes);
}

TEST_F(P2PConnectorWriteWorkerTest, RemainingBudgetIgnoresRemoteClockOnBothWorkers) {
    auto source_request = request();
    source_request.set_deadline_ms(currentTimeMs() - 60000);
    source_request.set_transfer_timeout_ms(3000);
    auto target_request = source_request;
    target_request.set_deadline_ms(currentTimeMs() + 60000);
    auto          receive = std::async(std::launch::async, [&] {
        FunctionResponsePB response;
        return executeWrite(*prefill_connector_, target_request, response);
    });
    LeaseSnapshot status;
    ASSERT_TRUE(awaitSealed(*prefill_, source_request.unique_key(), status));
    auto send = std::async(std::launch::async, [&] {
        FunctionResponsePB response;
        return executeWrite(*decode_connector_, source_request, response);
    });
    sender_->begin();
    for (const auto& [sent, callback] : sender_->pending) {
        EXPECT_GT(sent.timeout_ms, 0);
        EXPECT_LE(sent.timeout_ms, 3000);
    }
    sender_->finish();
    EXPECT_TRUE(receive.get());
    EXPECT_TRUE(send.get());
    EXPECT_EQ(source_->bytes, target_->bytes);
}

TEST_F(P2PConnectorWriteWorkerTest, SourceTpPartitionAndCpSliceCopyIntoWholeSmallerDestination) {
    target_->block_bytes = 4;
    for (bool cp_slice : {false, true}) {
        target_->bytes      = {};
        auto source_request = request();
        source_request.set_unique_key(cp_slice ? "cp-scatter" : "tp-scatter");
        source_request.set_deadline_ms(currentTimeMs() + 3000);
        auto destination_request = source_request;
        for (auto& route : *source_request.mutable_routes()) {
            if (cp_slice) {
                route.set_slice_mode(static_cast<int>(CpBlockSliceMode::EQUAL_BYTES));
                route.set_slice_count(2);
                route.set_slice_index(1);
            } else {
                route.set_partition_count(2);
                route.set_partition_id(1);
            }
        }
        auto          receive = std::async(std::launch::async, [&]() {
            FunctionResponsePB response;
            return executeWrite(*prefill_connector_, destination_request, response)
                   && response.p2p_response().error_code() == ErrorCodePB::NONE_ERROR;
        });
        LeaseSnapshot status;
        ASSERT_TRUE(awaitSealed(*prefill_, source_request.unique_key(), status));
        auto send = std::async(std::launch::async, [&]() {
            FunctionResponsePB response;
            return executeWrite(*decode_connector_, source_request, response)
                   && response.p2p_response().error_code() == ErrorCodePB::NONE_ERROR;
        });
        sender_->begin();
        sender_->finish();
        EXPECT_TRUE(receive.get());
        EXPECT_TRUE(send.get());
        for (size_t layer = 0; layer < 2; ++layer) {
            for (size_t block = 1; block <= 2; ++block) {
                for (size_t offset = 0; offset < 4; ++offset) {
                    EXPECT_EQ(target_->bytes[layer][block][offset], source_->bytes[layer][block][offset + 4]);
                    EXPECT_EQ(target_->bytes[layer][block][offset + 4], 0);
                }
            }
        }
    }
}

TEST_F(P2PConnectorWriteWorkerTest, TcpCopiesGpuTpScatterMergeAndCpSlicesExactly) {
    auto source = std::make_shared<WriteCudaBufferConverter>();
    auto target = std::make_shared<WriteCudaBufferConverter>();
    source->bytes.copy_(torch::arange(64, source->bytes.options()).reshape({2, 4, 8}));
    auto       receiver = std::make_shared<transfer::tcp::TcpKVCacheReceiver>();
    auto       sender   = std::make_shared<transfer::tcp::TcpKVCacheSender>();
    const auto port     = autil::NetUtil::randomPort();
    ASSERT_TRUE(receiver->init(port, 1, 1));
    ASSERT_TRUE(sender->init(1));
    auto source_connector = makeWriteDecodeConnector(config_, source, sender);
    auto target_connector = makeWritePrefillConnector(config_, target, receiver);
    ASSERT_TRUE(source_connector->decode_->write_worker_->init());
    for (int mode = 0; mode < 3; ++mode) {
        SCOPED_TRACE(mode);
        const bool merge    = mode == 2;
        source->block_bytes = merge ? 4 : 8;
        target->block_bytes = merge ? 8 : 4;
        target->bytes.zero_();
        c10::cuda::getCurrentCUDAStream().synchronize();
        auto source_request = request();
        source_request.set_unique_key("tcp-asymmetric-" + std::to_string(mode));
        source_request.set_deadline_ms(currentTimeMs() + 10000);
        source_request.mutable_peer_workers(0)->set_cache_store_port(port);
        auto target_request = source_request;
        for (auto& route : *(merge ? target_request.mutable_routes() : source_request.mutable_routes())) {
            if (mode == 1) {
                route.set_slice_mode(static_cast<int>(CpBlockSliceMode::EQUAL_BYTES));
                route.set_slice_count(2);
                route.set_slice_index(1);
            } else {
                route.set_partition_count(2);
                route.set_partition_id(1);
            }
        }
        auto          receive = std::async(std::launch::async, [&]() {
            FunctionResponsePB response;
            return executeWrite(*target_connector, target_request, response);
        });
        LeaseSnapshot status;
        ASSERT_TRUE(awaitSealed(*target_connector->prefill_->write_worker_, source_request.unique_key(), status));
        FunctionResponsePB response;
        EXPECT_TRUE(executeWrite(*source_connector, source_request, response));
        EXPECT_TRUE(receive.get());
        const auto actual         = target->bytes.cpu();
        const auto expected       = source->bytes.cpu();
        const auto actual_bytes   = actual.accessor<uint8_t, 3>();
        const auto expected_bytes = expected.accessor<uint8_t, 3>();
        for (int layer = 0; layer < 2; ++layer) {
            for (int block = 1; block <= 2; ++block) {
                for (int offset = 0; offset < 4; ++offset) {
                    EXPECT_EQ(actual_bytes[layer][block][offset + (merge ? 4 : 0)],
                              expected_bytes[layer][block][offset + (merge ? 0 : 4)]);
                    EXPECT_EQ(actual_bytes[layer][block][offset + (merge ? 0 : 4)], 0);
                }
            }
        }
    }
}

TEST_F(P2PConnectorWriteWorkerTest, CpSliceSelectsOnlyRequestedSourceBytes) {
    auto plan = workerPlan();
    for (auto& route : plan.routes) {
        route.slice = {CpBlockSliceMode::EQUAL_BYTES, 2, 1};
    }
    std::vector<p2p_internal::WriteTransferUnit> units;
    ASSERT_TRUE(
        p2p_internal::buildWriteUnits("cp-source-slice", currentTimeMs() + 5000, plan, config_, source_, true, units)
            .ok());
    ASSERT_EQ(units.size(), 2u);
    for (size_t layer = 0; layer < units.size(); ++layer) {
        for (const auto& [key, info] : units[layer].blocks) {
            ASSERT_EQ(info->blocks.size(), 1u);
            EXPECT_EQ(info->blocks.front().size_bytes, 4u);
            EXPECT_EQ(info->blocks.front().addr, source_->bytes[layer][key - 100].data() + 4);
        }
    }
}

TEST_F(P2PConnectorWriteWorkerTest, SourceCancellationSurvivesLocalPhysicalStop) {
    auto group = decode_->holdSourceResource(
        "source-local-stopped", currentTimeMs() + 1000, std::make_shared<KVCacheResource>());
    ASSERT_NE(group, nullptr);
    group->lease->seal();
    ASSERT_TRUE(group->lease->isStopped());
    group->cancel();
    EXPECT_TRUE(group->cancelled);
    EXPECT_NE(group->sourceResource(), nullptr);
}

TEST_F(P2PConnectorWriteWorkerTest, CancellationBeforeStartRejectsDelayedBroadcast) {
    auto req = request();
    req.set_type(CANCEL_WRITE);
    FunctionResponsePB response;
    ASSERT_TRUE(executeWrite(*prefill_connector_, req, response));
    EXPECT_TRUE(response.p2p_response().lease_status().stopped());
    response.Clear();
    ASSERT_TRUE(executeWrite(*decode_connector_, req, response));
    EXPECT_FALSE(response.p2p_response().has_lease_status());
    req.set_type(WRITE);
    EXPECT_FALSE(executeWrite(*prefill_connector_, req, response));
    EXPECT_FALSE(executeWrite(*decode_connector_, req, response));
    EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_EQ(receiver_->registrations, 0);
    EXPECT_EQ(sender_->pendingCount(), 0);
}

TEST_F(P2PConnectorWriteWorkerTest, PartialRegistrationFailureRemovesRegisteredTasks) {
    receiver_->fail_after  = 1;
    auto               req = request();
    FunctionResponsePB response;
    EXPECT_FALSE(executeWrite(*prefill_connector_, req, response));
    EXPECT_EQ(receiver_->tasks.getTaskCount(), 0);
    LeaseSnapshot lease;
    ASSERT_TRUE(queryLease(*prefill_, req.unique_key(), lease));
    EXPECT_TRUE(lease.stopped);
}
class WriteRpcEngine: public EngineBase {
public:
    explicit WriteRpcEngine(std::shared_ptr<KVCacheManager> manager): EngineBase(EngineInitParams()) {
        resource_context_.cache_manager = std::move(manager);
    }
    GenerateStreamPtr enqueue(const std::shared_ptr<GenerateInput>&) override {
        return nullptr;
    }
    void         enqueue(GenerateStreamPtr&) override {}
    absl::Status startLoop() override {
        return absl::OkStatus();
    }
    absl::Status stop() override {
        return absl::OkStatus();
    }
    absl::StatusOr<GenerateStreamPtr> preRun(const std::shared_ptr<GenerateInput>&, preRunMode) override {
        return absl::UnimplementedError("unused in write RPC tests");
    }
    KVCacheInfo getCacheStatusInfo(int64_t, bool) override {
        return {};
    }
};

class WriteRpcService: public RpcService::Service {
public:
    LocalRpcServer       local;
    std::atomic<bool>    lose_start_response{false};
    std::atomic<bool>    omit_control_status{false};
    std::atomic<bool>    lose_cancel_response{false};
    std::atomic<bool>    lose_lease_response{false};
    std::atomic<int>     cancel_handlers{0};
    std::atomic<int>     cancel_completions{0};
    std::atomic<int>     cancel_overlaps{0};
    std::atomic<int64_t> cancel_max_us{0};
    grpc::Status         ExecuteFunction(grpc::ServerContext*     context,
                                         const FunctionRequestPB* request,
                                         FunctionResponsePB*      response) override {
        const bool cancel   = request->p2p_request().type() == CANCEL_WRITE;
        const auto start_us = currentTimeUs();
        if (cancel && cancel_handlers.fetch_add(1) != 0)
            ++cancel_overlaps;
        auto status = local.ExecuteFunction(context, request, response);
        if (cancel) {
            const auto elapsed_us = currentTimeUs() - start_us;
            auto       maximum_us = cancel_max_us.load();
            while (maximum_us < elapsed_us && !cancel_max_us.compare_exchange_weak(maximum_us, elapsed_us)) {}
            ++cancel_completions;
        }
        if ((cancel && lose_cancel_response)
            || (request->p2p_request().type() == QUERY_LEASE_STATUS && lose_lease_response)) {
            while (!context->IsCancelled())
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (request->p2p_request().type() == HANDLE_WRITE && lose_start_response && status.ok()) {
            while (!context->IsCancelled()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        } else if (request->p2p_request().type() != HANDLE_WRITE && omit_control_status) {
            response->Clear();
        }
        if (cancel)
            --cancel_handlers;
        return status;
    }
};

class P2PConnectorWriteRpcTest: public P2PConnectorWriteWorkerTest {
protected:
    void SetUp() override {
        P2PConnectorWriteWorkerTest::SetUp();
        auto connector = std::shared_ptr<P2PConnector>(std::move(prefill_connector_));
        registration_ = std::make_shared<P2PSchedulerPrefillWrite::PrefillWriteRequest>(P2PNotification::nowMs() + 60000);
        registration_->registered_workers.assign(1, false);
        registration_->plan_digest = 123;
        connector->prefill_->write_scheduler_->requests_.emplace("write_request", registration_);
        address_ = startServer(std::move(connector), service_, server_, stub_, client_);
    }
    void TearDown() override {
        for (auto* server : {source_server_.get(), server_.get()}) {
            if (server) {
                server->Shutdown();
                server->Wait();
            }
        }
        std::lock_guard<std::mutex> lock(registration_->mutex);
        registration_->stopped = true;
    }
    std::string startServer(std::shared_ptr<P2PConnector>         connector,
                            WriteRpcService&                      service,
                            std::unique_ptr<grpc::Server>&        server,
                            std::unique_ptr<RpcService::Stub>&    stub,
                            std::shared_ptr<P2PBroadcastClient>&  client) {
        auto manager = std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 4, 1, DataType::TYPE_FP16),
                                                        /*warmup=*/true);
        manager->p2p_connector_ = std::move(connector);
        service.local.engine_   = std::make_shared<WriteRpcEngine>(std::move(manager));
        grpc::ServerBuilder builder;
        int                 port = 0;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(&service);
        server = builder.BuildAndStart();
        EXPECT_NE(server, nullptr);
        const auto address = "127.0.0.1:" + std::to_string(port);
        stub               = RpcService::NewStub(grpc::CreateChannel(address, grpc::InsecureChannelCredentials()));
        client             = std::make_shared<P2PBroadcastClient>(std::vector<std::string>{address});
        EXPECT_TRUE(client->init());
        return address;
    }
    void startSourceServer() {
        startServer(std::shared_ptr<P2PConnector>(std::move(decode_connector_)),
                    source_service_,
                    source_server_,
                    source_stub_,
                    source_client_);
    }
    grpc::Status callRpc(RpcService::Stub&                       stub,
                         const P2PConnectorBroadcastTpRequestPB& req,
                         P2PConnectorBroadcastType               type,
                         FunctionResponsePB&                     response,
                         int                                     timeout_ms) {
        FunctionRequestPB function;
        function.mutable_p2p_request()->CopyFrom(req);
        function.mutable_p2p_request()->set_type(type);
        grpc::ClientContext rpc_context;
        rpc_context.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
        return stub.ExecuteFunction(&rpc_context, function, &response);
    }
    grpc::Status
    startRpc(const P2PConnectorBroadcastTpRequestPB& req, FunctionResponsePB& response, int timeout_ms = 2000) {
        return callRpc(*stub_, req, HANDLE_WRITE, response, timeout_ms);
    }
    grpc::Status callSourceRpc(const P2PConnectorBroadcastTpRequestPB& req,
                               P2PConnectorBroadcastType               type,
                               FunctionResponsePB&                     response,
                               int                                     timeout_ms = 5000) {
        return callRpc(*source_stub_, req, type, response, timeout_ms);
    }
    std::shared_ptr<P2PConnectorAsyncWriteContext> makeSourceWriteContext(
        const std::string&                                     key,
        int64_t                                                deadline,
        int64_t                                                timeout_ms,
        const std::shared_ptr<p2p_internal::WriteTaskGroup>&   group,
        std::atomic<int>&                                      releases) {
        auto context = std::make_shared<P2PConnectorAsyncWriteContext>(
            key,
            deadline,
            source_client_,
            timeout_ms,
            timeout_ms,
            [group, &releases] {
                group->cancel();
                group->releaseSourceResource();
                ++releases;
            },
            nullptr,
            group->sourceResource());
        EXPECT_TRUE(context->beginKickoff());
        EXPECT_TRUE(context->beginPeerCall({}));
        return context;
    }
    P2PBroadcastClient::LeaseStatusResult control(const P2PConnectorBroadcastTpRequestPB& req,
                                                  P2PConnectorBroadcastType               type) {
        const auto result = type == QUERY_LEASE_STATUS ?
                                client_->queryLeaseStatusAsync(req.unique_key(), HANDLE_WRITE, 1000) :
                                client_->controlWriteAsync(req.unique_key(), type, req.deadline_ms(), 1000);
        if (!result || !result->waitDone(1000, false))
            return {};
        return P2PBroadcastClient::leaseStatus(result);
    }
    std::shared_ptr<P2PSchedulerPrefillWrite::PrefillWriteRequest> registration_;
    WriteRpcService                                                service_;
    std::unique_ptr<grpc::Server>                                  server_;
    std::string                                                    address_;
    std::unique_ptr<RpcService::Stub>                              stub_;
    std::shared_ptr<P2PBroadcastClient>                            client_;
    WriteRpcService                                                source_service_;
    std::unique_ptr<grpc::Server>                                  source_server_;
    std::unique_ptr<RpcService::Stub>                              source_stub_;
    std::shared_ptr<P2PBroadcastClient>                            source_client_;
};

TEST_F(P2PConnectorWriteRpcTest, LegacyStartProvesPeerNeverStartedButCancelAloneCannotReleaseSource) {
    startSourceServer();
    DecodeWriteHelper helper;
    const auto        deadline = currentTimeMs() + 60000;
    for (const bool start : {true, false}) {
        const auto                     key      = start ? "legacy-start" : "legacy-cancel";
        auto                           resource = std::make_shared<KVCacheResource>();
        std::weak_ptr<KVCacheResource> owner    = resource;
        auto                           group    = decode_->holdSourceResource(key, deadline, std::move(resource));
        ASSERT_NE(group, nullptr);
        std::atomic<int> releases{0};
        auto             context = makeSourceWriteContext(key, deadline, 1000, group, releases);
        const auto       call_unimplemented_start = [&] {
            P2PConnectorStartWriteBackRequestPB request;
            request.set_unique_key(key);
            auto result =
                helper.write("127.0.0.1", std::stoi(address_.substr(address_.find(':') + 1)), request, deadline);
            ASSERT_NE(result, nullptr);
            ASSERT_TRUE(result->waitDone(1000, false));
            ASSERT_EQ(result->rpcStatusCode(0), grpc::StatusCode::UNIMPLEMENTED);
            context->setPeerCallResult(result);
            context->checkDone();
        };
        if (start) {
            call_unimplemented_start();
        } else {
            context->cancel();
            auto result = helper.cancel(address_, key, deadline, 1000);
            ASSERT_NE(result, nullptr);
            ASSERT_TRUE(result->waitDone(1000, false));
            ASSERT_EQ(result->rpcStatusCode(0), grpc::StatusCode::UNIMPLEMENTED);
            context->peer_cancel_result_ = result;
            context->checkCancelDone();
        }
        EXPECT_EQ(context->peer_stopped_, start);
        EXPECT_TRUE(context->resourceHoldPending());
        EXPECT_FALSE(owner.expired());
        auto cancelled = source_client_->controlWriteAsync(key, CANCEL_WRITE, deadline, 1000);
        ASSERT_NE(cancelled, nullptr);
        ASSERT_TRUE(cancelled->waitDone(1000, false));
        context->control_result_ = cancelled;
        context->checkCancelDone();
        EXPECT_TRUE(context->resourceHoldPending());
        auto lease = source_client_->queryLeaseStatusAsync(key, WRITE, 1000);
        ASSERT_NE(lease, nullptr);
        ASSERT_TRUE(lease->waitDone(1000, false));
        context->lease_result_ = lease;
        context->checkCancelDone();
        if (!start) {
            EXPECT_TRUE(context->resourceHoldPending());
            EXPECT_FALSE(owner.expired());
            EXPECT_EQ(releases, 0);
            call_unimplemented_start();
        }
        EXPECT_FALSE(context->resourceHoldPending());
        EXPECT_TRUE(owner.expired());
        context->checkDone();
        context->checkCancelDone();
        EXPECT_EQ(releases, 1);
    }
}

TEST_F(P2PConnectorWriteRpcTest, SenderCancelReturnsBeforeEveryPhysicalSendAndLeaseConfirmsStop) {
    startSourceServer();
    const auto         req = request();
    FunctionResponsePB receive_response, send_response, cancel_response;
    auto               receiving = std::async(std::launch::async, [&]() { return startRpc(req, receive_response); });
    LeaseSnapshot      receiver_lease;
    EXPECT_TRUE(
        awaitWrite([&] { return queryLease(*prefill_, req.unique_key(), receiver_lease) && receiver_lease.sealed; }));
    auto sending = std::async(std::launch::async, [&]() { return callSourceRpc(req, WRITE, send_response); });
    sender_->begin();
    auto cancelling = std::async(std::launch::async, [&]() { return callSourceRpc(req, CANCEL_WRITE, cancel_response); });
    EXPECT_EQ(cancelling.wait_for(std::chrono::milliseconds(200)), std::future_status::ready);
    EXPECT_EQ(sending.wait_for(std::chrono::milliseconds(200)), std::future_status::ready);
    EXPECT_TRUE(cancelling.get().ok());
    EXPECT_EQ(cancel_response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_FALSE(cancel_response.p2p_response().has_lease_status());
    auto lease = [&] {
        auto result = source_client_->queryLeaseStatusAsync(req.unique_key(), WRITE, 1000);
        EXPECT_NE(result, nullptr);
        if (result) {
            EXPECT_TRUE(result->waitDone(1000, false));
        }
        return P2PBroadcastClient::leaseStatus(result);
    };
    EXPECT_FALSE(lease().allStopped());
    sender_->finish(false, 1);
    EXPECT_FALSE(lease().allStopped());
    sender_->finish(false);
    EXPECT_TRUE(lease().allStopped());
    const auto send_status = sending.get();
    EXPECT_EQ(send_status.error_code(), grpc::StatusCode::INTERNAL);
    EXPECT_FALSE(send_status.error_details().empty());
    EXPECT_NE(send_status.error_message().find(req.unique_key()), std::string::npos);
    EXPECT_FALSE(send_response.has_p2p_response());
    EXPECT_FALSE(receiving.get().ok());
}

TEST_F(P2PConnectorWriteRpcTest, RepeatedCancelTimeoutsDoNotBlockHandlersOrReleaseSourceBeforeLeaseProof) {
    startSourceServer();
    const auto req      = request();
    auto       resource = std::make_shared<KVCacheResource>();
    resource->initGroups(*config_.cache_config);
    for (const auto& tag : resource->groupTags())
        resource->mutableBlockIds(tag).assign({1, 2});
    std::weak_ptr<KVCacheResource> owner = resource;
    auto group = decode_->holdSourceResource(req.unique_key(), req.deadline_ms(), std::move(resource));
    ASSERT_NE(group, nullptr);
    std::atomic<int> releases{0};
    auto             context     = makeSourceWriteContext(req.unique_key(), req.deadline_ms(), 30, group, releases);
    auto             peer_call   = std::make_shared<DecodeWriteHelper::Result::WorkerRpcContext>();
    auto             peer_result = std::make_shared<DecodeWriteHelper::Result>(
        std::vector<std::shared_ptr<DecodeWriteHelper::Result::WorkerRpcContext>>{peer_call});
    context->setPeerCallResult(peer_result);
    P2PConnectorAsyncWriteContextChecker checker;
    P2PConnectorSchedulerConfig          checker_config;
    checker_config.cache_config = config_.cache_config;
    ASSERT_TRUE(checker.init(checker_config));
    FunctionResponsePB receive_response, send_response;
    auto          receiving = std::async(std::launch::async, [&] { return startRpc(req, receive_response, 5000); });
    LeaseSnapshot receiver_lease;
    EXPECT_TRUE(
        awaitWrite([&] { return queryLease(*prefill_, req.unique_key(), receiver_lease) && receiver_lease.sealed; }));
    auto sending = std::async(std::launch::async, [&] { return callSourceRpc(req, WRITE, send_response); });
    sender_->begin();
    source_service_.lose_cancel_response = true;
    context->cancel();
    EXPECT_TRUE(checker.addContext(context));
    EXPECT_TRUE(awaitWrite([&] { return source_service_.cancel_completions >= 4; }));
    EXPECT_EQ(source_service_.cancel_overlaps, 0);
    EXPECT_LT(source_service_.cancel_max_us, 200000);
    {
        std::lock_guard<std::mutex> lock(context->mutex_);
        EXPECT_FALSE(context->worker_cancelled_);
    }
    EXPECT_EQ(releases, 0);
    EXPECT_TRUE(context->resourceHoldPending());
    EXPECT_FALSE(owner.expired());
    source_service_.lose_cancel_response = false;
    EXPECT_TRUE(awaitWrite([&] {
        std::lock_guard<std::mutex> lock(context->mutex_);
        return context->worker_cancelled_;
    }));
    EXPECT_TRUE(prefill_->cancelWrite(req.unique_key(), req.deadline_ms()));
    for (const auto& task : sender_->active)
        task->notifyDone(false, transfer::TransferErrorCode::CANCELLED, "receiver stopped");
    EXPECT_FALSE(receiving.get().ok());
    peer_call->response.set_error_code(ErrorCodePB::CANCELLED);
    peer_call->response.set_stopped(true);
    peer_result->finishRank(0, true);
    context->checkDone();
    EXPECT_FALSE(owner.expired());
    sender_->finish(false, 1);
    EXPECT_EQ(releases, 0);
    EXPECT_FALSE(owner.expired());
    source_service_.lose_lease_response = true;
    EXPECT_TRUE(awaitWrite([&] {
        std::lock_guard<std::mutex> lock(context->mutex_);
        return context->lease_result_ && !context->lease_result_->done();
    }));
    sender_->finish(false);
    EXPECT_FALSE(sending.get().ok());
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(releases, 0);
    EXPECT_TRUE(context->resourceHoldPending());
    EXPECT_FALSE(owner.expired());
    source_service_.lose_lease_response = false;
    EXPECT_TRUE(awaitWrite([&] { return !context->resourceHoldPending() && owner.expired(); }));
    checker.stop();
    context->cancel();
    context->checkCancelDone();
    EXPECT_EQ(releases, 1);
    EXPECT_EQ(source_service_.cancel_handlers, 0);
    EXPECT_EQ(source_service_.cancel_overlaps, 0);
}

TEST_F(P2PConnectorWriteRpcTest, ExpiredSenderLeaseIsRecreatedBeforeSourceRelease) {
    decode_->stopCleanupThread();
    startSourceServer();
    const std::string              key      = "expired-sender-lease";
    const auto                     deadline = currentTimeMs() + 60000;
    auto                           resource = std::make_shared<KVCacheResource>();
    std::weak_ptr<KVCacheResource> owner    = resource;
    int                            releases = 0;
    auto                           context  = std::make_shared<P2PConnectorAsyncWriteContext>(
        key, deadline, source_client_, 1000, 1000, [source = std::move(resource), &releases]() mutable {
            source.reset();
            ++releases;
        });
    ASSERT_TRUE(context->beginKickoff());
    ASSERT_TRUE(context->beginPeerCall({}));
    context->cancel();
    context->peer_stopped_ = true;

    auto cancelled = source_client_->controlWriteAsync(key, CANCEL_WRITE, deadline, 1000);
    ASSERT_NE(cancelled, nullptr);
    ASSERT_TRUE(cancelled->waitDone(1000, false));
    ASSERT_TRUE(cancelled->success());
    context->control_result_ = cancelled;
    context->checkCancelDone();
    ASSERT_TRUE(context->worker_cancelled_);
    EXPECT_TRUE(context->resourceHoldPending());
    EXPECT_FALSE(owner.expired());

    {
        std::lock_guard<std::mutex> lock(decode_->mutex_);
        ASSERT_EQ(decode_->groups_.at(key)->sourceResource(), nullptr);
    }
    expireGroupTtl(*decode_, key);
    decode_->cleanup();
    LeaseSnapshot lease;
    ASSERT_FALSE(queryLease(*decode_, key, lease));
    auto missing = source_client_->queryLeaseStatusAsync(key, WRITE, 1000);
    ASSERT_NE(missing, nullptr);
    ASSERT_TRUE(missing->waitDone(1000, false));
    ASSERT_FALSE(P2PBroadcastClient::leaseStatus(missing).success);
    context->lease_result_ = missing;
    context->checkCancelDone();
    EXPECT_FALSE(context->worker_cancelled_);
    EXPECT_TRUE(context->resourceHoldPending());
    EXPECT_FALSE(owner.expired());
    EXPECT_EQ(releases, 0);

    auto pool = std::make_shared<autil::ThreadPool>(1, 8, nullptr, "ExpiredLeaseControl");
    ASSERT_TRUE(pool->start());
    EXPECT_TRUE(awaitWrite([&] {
        context->checkCancelDone();
        context->runControl(pool);
        return !context->resourceHoldPending();
    }));
    pool->stop(autil::ThreadPoolBase::STOP_AFTER_QUEUE_EMPTY);
    EXPECT_GE(source_service_.cancel_completions, 2);
    EXPECT_TRUE(queryLease(*decode_, key, lease));
    EXPECT_TRUE(lease.stopped);
    EXPECT_TRUE(owner.expired());
    EXPECT_EQ(releases, 1);
    context->checkCancelDone();
    context->cancel();
    EXPECT_EQ(releases, 1);
}

TEST_F(P2PConnectorWriteRpcTest, FailedStartLosesStatusAndLeaseWaitsForPhysicalStop) {
    receiver_->fail_after    = 1;
    receiver_->start_on_recv = true;
    auto               req   = request();
    FunctionResponsePB response;
    EXPECT_EQ(startRpc(req, response).error_code(), grpc::StatusCode::INTERNAL);
    EXPECT_FALSE(response.has_p2p_response());
    EXPECT_FALSE(control(req, CANCEL_HANDLE_WRITE).allStopped());
    receiver_->active->notifyDone(true);
    EXPECT_TRUE(control(req, QUERY_LEASE_STATUS).allStopped());
}

TEST_F(P2PConnectorWriteRpcTest, RpcTimeoutDoesNotProveStopped) {
    receiver_->start_on_recv = true;
    auto req                 = request();
    req.mutable_routes()->DeleteSubrange(1, 1);
    FunctionResponsePB response;
    EXPECT_EQ(startRpc(req, response, 100).error_code(), grpc::StatusCode::DEADLINE_EXCEEDED);
    EXPECT_FALSE(response.has_p2p_response());
    EXPECT_FALSE(control(req, CANCEL_HANDLE_WRITE).allStopped());
    EXPECT_FALSE(control(req, QUERY_LEASE_STATUS).allStopped());
    receiver_->active->notifyDone(true);
    EXPECT_TRUE(control(req, QUERY_LEASE_STATUS).allStopped());
}

TEST_F(P2PConnectorWriteRpcTest, UnknownLeaseCannotConfirmStoppedUntilCancelFencesLateStart) {
    auto req = request();
    EXPECT_FALSE(control(req, QUERY_LEASE_STATUS).allStopped());
    EXPECT_TRUE(control(req, CANCEL_HANDLE_WRITE).allStopped());
    FunctionResponsePB response;
    EXPECT_EQ(startRpc(req, response).error_code(), grpc::StatusCode::INTERNAL);
    EXPECT_EQ(receiver_->registrations, 0);
}

TEST_F(P2PConnectorWriteRpcTest, MissingLeaseOrFailedRankCannotConfirmStopped) {
    auto req = request();
    EXPECT_TRUE(control(req, CANCEL_HANDLE_WRITE).allStopped());
    service_.omit_control_status = true;
    EXPECT_FALSE(control(req, QUERY_LEASE_STATUS).allStopped());
    service_.omit_control_status = false;
    P2PBroadcastClient partial({address_, "127.0.0.1:1"});
    ASSERT_TRUE(partial.init());
    const auto result = partial.controlWriteAsync(req.unique_key(), CANCEL_HANDLE_WRITE, req.deadline_ms(), 100);
    ASSERT_TRUE(result);
    result->waitDone(100, false);
    EXPECT_FALSE(P2PBroadcastClient::leaseStatus(result).allStopped());
}

TEST_F(P2PConnectorWriteRpcTest, FinalResponseCarriesReceiveSuccessWithoutStatusPolling) {
    auto               req = request();
    FunctionResponsePB response;
    auto               rpc = std::async(std::launch::async, [&]() { return startRpc(req, response); });
    LeaseSnapshot      lease;
    ASSERT_TRUE(awaitWrite([&]() { return queryLease(*prefill_, req.unique_key(), lease) && lease.sealed; }));
    EXPECT_EQ(rpc.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
    for (const auto& route : req.routes()) {
        const auto& layer = route.layer_blocks(0);
        auto        task  = receiver_->tasks.getTask(P2PKeyUtil::makeWriteBackRouteLayerKey(
            req.unique_key(), layer.layer_id(), layer.cache_tag(), route.route_id(), req.plan_digest()));
        ASSERT_NE(task, nullptr);
        task->notifyDone(true);
    }
    EXPECT_TRUE(rpc.get().ok());
    EXPECT_EQ(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
}

}  // namespace
}  // namespace rtp_llm
