#include <atomic>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <gtest/gtest.h>
#include "grpc++/grpc++.h"

#include "autil/NetUtil.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnector.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorBackend.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorDecode.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorPrefill.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PWorkerPrefillRead.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PWorkerDecodeRead.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PSchedulerPrefillRead.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PSchedulerDecodeRead.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/PipelineLayoutCodec.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/ShardLayoutFactory.h"
#include "rtp_llm/cpp/cache/connector/p2p/test/P2PLayoutTestUtils.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorResourceStore.h"
#include "rtp_llm/cpp/cache/connector/p2p/test/MockGenerateStream.h"
#include "rtp_llm/cpp/cache/connector/Meta.h"
#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/cpp/utils/Exception.h"
#include "rtp_llm/cpp/cache/connector/p2p/test/TestRpcServer.h"
#include "rtp_llm/cpp/model_rpc/RpcErrorCode.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"
#include "rtp_llm/cpp/cache/connector/p2p/LayerBlockConverter.h"
#include "rtp_llm/cpp/cache/connector/p2p/LayerBlockConverterImpl.h"
#include "rtp_llm/cpp/cache/BlockInfo.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

// Mock LayerBlockConverter for testing
class MockLayerBlockConverter: public LayerBlockConverter {
public:
    std::vector<BlockInfo> convertIndexToBuffer(int /*layer_id*/,
                                                const std::string& /*cache_tag*/,
                                                int /*block_id*/,
                                                int /*partition_count*/,
                                                int /*partition_id*/) const override {
        static char mock_block[1024];
        BlockInfo info;
        info.is_cuda    = true;
        info.addr       = mock_block;
        info.size_bytes = 1024;
        return {info};
    }

    std::vector<std::pair<BlockInfo, size_t>> getAllBuffers() const override {
        return {};
    }

};

class RecordingModuleLayerBlockConverter: public LayerBlockConverter {
public:
    struct ConversionCall {
        int         layer_id;
        std::string cache_tag;
    };

    std::vector<BlockInfo> convertIndexToBuffer(int                layer_id,
                                                const std::string& cache_tag,
                                                int /*block_id*/,
                                                int /*partition_count*/,
                                                int /*partition_id*/) const override {
        {
            std::lock_guard<std::mutex> lock(calls_mutex_);
            conversion_calls_.push_back({layer_id, cache_tag});
        }
        static char mock_block[1024];
        BlockInfo   info;
        info.is_cuda    = true;
        info.addr       = mock_block;
        info.size_bytes = 1024;
        return {info};
    }

    std::vector<std::pair<BlockInfo, size_t>> getAllBuffers() const override {
        return {};
    }

    std::vector<ConversionCall> conversionCalls() const {
        std::lock_guard<std::mutex> lock(calls_mutex_);
        return conversion_calls_;
    }

private:
    mutable std::mutex                  calls_mutex_;
    mutable std::vector<ConversionCall> conversion_calls_;
};

class P2PConnectorTest: public ::testing::Test {
protected:
    void SetUp() override {
        RuntimeConfig runtime_config;
        for (int i = 0; i < 2; ++i) {
            auto service = std::make_unique<TestRpcService>();
            auto server  = std::make_unique<TestRpcServer>(std::move(service));
            ASSERT_TRUE(server->start());
            tp_broadcast_servers_.push_back(std::move(server));
            tp_broadcast_addrs_.push_back("127.0.0.1:" + std::to_string(tp_broadcast_servers_.back()->listenPort()));
        }
        runtime_config.worker_grpc_addrs = tp_broadcast_addrs_;

        CacheStoreConfig cache_store_config;
        cache_store_config.cache_store_rdma_mode        = false;
        cache_store_config.messager_io_thread_count     = 1;
        cache_store_config.messager_worker_thread_count = 1;

        ParallelismConfig parallelism_config;
        parallelism_config.tp_size = 2;
        parallelism_config.tp_rank = 0;

        PDSepConfig pd_sep_config;
        pd_sep_config.role_type                      = RoleType::PREFILL;
        pd_sep_config.cache_store_listen_port        = 0;
        pd_sep_config.cache_store_rdma_mode          = false;

        config_ = P2PConnectorConfig::create(runtime_config,
                                             cache_store_config,
                                             parallelism_config,
                                             pd_sep_config,
                                             /*layer_all_num=*/2,
                                             /*llm_kv_block_size_bytes=*/0);
        config_.scheduler_config.cache_config =
            test::shareTestCacheConfig(test::makeTestCacheTopology(/*group_num=*/2, /*layer_num=*/2, {{0}, {1}}));
        config_.worker_config.cache_config = config_.scheduler_config.cache_config;
        config_.scheduler_config.pipeline_layout = testLayout(RoleType::PREFILL, 2);
        config_.scheduler_config.worker_addrs    = {"127.0.0.1:12345:10001", "127.0.0.1:12346:10002"};

        mock_layer_block_converter_ = std::make_shared<MockLayerBlockConverter>();

        connector_ = std::make_unique<P2PConnector>(config_, mock_layer_block_converter_, nullptr);
        ASSERT_TRUE(connector_->init());
    }

    void TearDown() override {
        connector_.reset();
        tp_broadcast_servers_.clear();
    }

    // 创建有效的 KVCacheResource（使用 initGroups + groupBlocks/blocks/cacheKeys 公开 API）
    KVCacheResourcePtr createValidKVCacheResource(int num_layers = 2, int blocks_per_layer = 2) {
        auto             resource = std::make_shared<KVCacheResource>();
        std::vector<std::vector<int>> layer_group_ids;
        layer_group_ids.reserve(static_cast<size_t>(num_layers));
        for (int i = 0; i < num_layers; ++i) {
            layer_group_ids.push_back({i});
        }
        resource->initGroups(CacheConfig({test::makeTestCacheTopology(num_layers, num_layers, layer_group_ids)}));

        for (int layer_id = 0; layer_id < num_layers; ++layer_id) {
            for (int i = 0; i < blocks_per_layer; ++i) {
                resource->mutableBlockIds("group" + std::to_string(layer_id)).add({i});
            }
        }

        for (int i = 0; i < blocks_per_layer; ++i) {
            resource->cacheKeys().push_back(1000 + i);
        }

        return resource;
    }

    std::string testLayout(RoleType role, int tp_size) const {
        const auto& scheduler = config_.scheduler_config;
        auto        pc        = scheduler.parallelism_config;
        pc.tp_size            = tp_size;
        return test::singleStageP2PTestLayout(*scheduler.cache_config, pc, role, scheduler.cache_key_tokens_per_block);
    }

    // 创建有效的 P2PConnectorStartLoadRequest
    P2PConnectorStartLoadRequestPB
    createValidStartLoadRequest(const std::string& unique_key, int64_t deadline_ms, int num_workers = 1) {
        P2PConnectorStartLoadRequestPB request;
        request.set_unique_key(unique_key);
        request.set_timeout_ms(deadline_ms - currentTimeMs());

        for (int i = 0; i < num_workers; ++i) {
            auto* worker = request.add_workers();
            worker->set_ip("127.0.0.1");
            worker->set_cache_store_port(12345 + i);
        }
        P2PSchedulerPrefillRead scheduler(config_.scheduler_config, nullptr, nullptr);
        request.set_decode_tp_size(num_workers);
        request.set_decode_pipeline_layout(testLayout(RoleType::DECODE, num_workers));
        const auto plan = scheduler.planFor(num_workers, unique_key, request.decode_pipeline_layout());
        RTP_LLM_CHECK_WITH_INFO(plan && plan->ok(), "test StartLoad plan must be valid");
        request.set_plan_digest(plan->plan.digest());
        for (const auto& route : plan->plan.routes) {
            request.add_active_route_ids(route.route_id);
        }

        return request;
    }

    /// 构造一个最小可用的 GenerateStream，通过 GenerateInput/GenerateConfig 直接设置
    /// P2P 路由所需字段（unique_key, request_id, deadline_ms），返回 owning shared_ptr。
    /// timeout_ms 是超时毫秒数（相对值），begin_time_us 是当前微秒时间戳，
    /// deadlineMs() = timeout_ms + begin_time_us/1000。
    std::shared_ptr<GenerateStream>
    createGenerateStream(const std::string& unique_key, int64_t request_id, int64_t timeout_ms) {
        auto config        = std::make_shared<GenerateConfig>();
        config->unique_key = unique_key;
        config->timeout_ms = static_cast<int>(timeout_ms);  // timeout in milliseconds (relative)

        auto input             = std::make_shared<GenerateInput>();
        input->request_id      = request_id;
        input->generate_config = config;
        input->input_ids       = torch::zeros({1}, torch::kInt32);
        input->begin_time_us   = currentTimeUs();  // Set begin_time_us to current time
        // Keep the stream deadline in sync with the registered request.
        const auto deadline_ms = connector_->streamStore()->requestDeadline(unique_key, timeout_ms);
        if (deadline_ms > 0) {
            input->begin_time_us = (deadline_ms - timeout_ms) * 1000;
        }

        return std::make_shared<MockGenerateStream>(input);
    }

    /// 构造 MockMeta，路由信息从 GenerateStream 中读取（与生产路径一致）。
    std::shared_ptr<MockMeta> createMockMeta(GenerateStream* stream, int prefill_tp_size = 1) {
        auto meta = std::make_shared<MockMeta>();
        meta->setRequestId(stream->streamId());
        meta->setUniqueKey(stream->uniqueKey());
        meta->setDeadlineMs(stream->deadlineMs());
        meta->setPrefillTpSize(prefill_tp_size);
        meta->setPrefillCpSize(1);
        meta->setPrefillPipelineLayout(testLayout(RoleType::PREFILL, prefill_tp_size));
        meta->setGenerateStream(stream);
        return meta;
    }

    P2PConnectorConfig createDecodeConfig() const {
        auto decode_config                        = config_;
        decode_config.role_type                   = RoleType::DECODE;
        decode_config.scheduler_config.role_type  = RoleType::DECODE;
        decode_config.scheduler_config.pipeline_layout = testLayout(RoleType::DECODE, 2);
        decode_config.tp_rank                     = 1;
        decode_config.worker_config.tp_rank       = 1;
        return decode_config;
    }

    P2PConnectorConfig createDecodeConfig(const CacheConfig& cache_config) const {
        RuntimeConfig runtime_config;
        runtime_config.worker_grpc_addrs = tp_broadcast_addrs_;

        CacheStoreConfig cache_store_config;
        cache_store_config.cache_store_rdma_mode        = false;
        cache_store_config.messager_io_thread_count     = 1;
        cache_store_config.messager_worker_thread_count = 1;

        ParallelismConfig parallelism_config;
        parallelism_config.tp_size = 2;
        parallelism_config.tp_rank = 1;

        PDSepConfig pd_sep_config;
        pd_sep_config.role_type               = RoleType::DECODE;
        pd_sep_config.cache_store_listen_port = 0;
        pd_sep_config.cache_store_rdma_mode   = false;

        return P2PConnectorConfig::create(
            runtime_config,
            cache_store_config,
            parallelism_config,
            pd_sep_config,
            cache_config.backedModuleLayerRange(kMainCacheModuleId).size,
            /*llm_kv_block_size_bytes=*/0,
            cache_config);
    }

protected:
    P2PConnectorConfig                          config_;
    std::shared_ptr<MockLayerBlockConverter>    mock_layer_block_converter_;
    std::unique_ptr<P2PConnector>               connector_;
    std::vector<std::unique_ptr<TestRpcServer>> tp_broadcast_servers_;
    std::vector<std::string>                    tp_broadcast_addrs_;
};

// ==================== handleRead 测试 ====================

TEST(P2PConnectorConfigValidationTest, RejectsInvalidTimeoutBeforeStartingBackends) {
    for (auto role : {RoleType::PREFILL, RoleType::DECODE}) {
        for (int64_t timeout : {int64_t{0}, int64_t{-1}, int64_t{std::numeric_limits<int32_t>::max()} + 1}) {
            P2PConnectorConfig config;
            config.role_type = role;
            config.scheduler_config.load_cache_timeout_ms = timeout;
            P2PConnector connector(config, std::make_shared<MockLayerBlockConverter>(), nullptr);
            EXPECT_FALSE(connector.init());
        }
    }
    P2PConnectorConfig config;
    config.role_type = RoleType::DECODE;
    config.scheduler_config.p2p_lease_query_timeout_ms = 0;
    P2PConnector connector(config, std::make_shared<MockLayerBlockConverter>(), nullptr);
    EXPECT_FALSE(connector.init());
}

TEST(P2PConnectorRegistrationTest, RegistersLayerStorageWithPhysicalBlockAlignment) {
    const auto config      = test::makeSimpleMhaCacheConfig(2, 8, 16, DataType::TYPE_FP16, 1, 64);
    auto       coordinator = std::make_shared<CoordinatorCacheManager>(config, AllocationType::HOST);
    ASSERT_TRUE(coordinator->init());
    LayerBlockConverterImpl converter(coordinator);
    const auto              buffers = converter.getAllBuffers();
    ASSERT_EQ(buffers.size(), 2u);

    const auto& group = config.mainTopology().groups().front();
    for (const auto& [buffer, alignment] : buffers) {
        EXPECT_EQ(alignment, group.kvBlockStrideBytes());
        EXPECT_EQ(buffer.size_bytes, alignment * group.block_num);
        EXPECT_LT(alignment, buffer.size_bytes);
    }
}

TEST_F(P2PConnectorTest, TransferBackendCreatesOnlyTheRequestedEndpoint) {
    auto sender = p2p_internal::createAndRegisterTransferBackend(
        config_.worker_config, mock_layer_block_converter_, transfer::TransferBackendRole::kSender, nullptr);
    ASSERT_NE(sender.sender, nullptr);
    EXPECT_EQ(sender.receiver, nullptr);

    auto receiver = p2p_internal::createAndRegisterTransferBackend(
        config_.worker_config, mock_layer_block_converter_, transfer::TransferBackendRole::kReceiver, nullptr);
    ASSERT_NE(receiver.receiver, nullptr);
    EXPECT_EQ(receiver.sender, nullptr);
}

TEST_F(P2PConnectorTest, UnifiedLeaseQueryPreservesReadAndWriteSemantics) {
    for (const bool writeback_enabled : {false, true}) {
        SCOPED_TRACE(writeback_enabled);
        auto config                 = createDecodeConfig();
        config.p2p_writeback_enable = writeback_enabled;
        P2PConnector decode(config, mock_layer_block_converter_, nullptr);
        ASSERT_TRUE(decode.init());
        FunctionRequestPB request;
        auto*             query = request.mutable_p2p_request();
        query->set_type(QUERY_LEASE_STATUS);
        query->set_lease_operation(READ);
        query->set_unique_key("missing-lease");
        FunctionResponsePB response;
        ASSERT_TRUE(decode.executeFunction(request, response));
        EXPECT_EQ(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
        ASSERT_TRUE(response.p2p_response().has_lease_status());
        EXPECT_TRUE(response.p2p_response().lease_status().sealed());
        EXPECT_TRUE(response.p2p_response().lease_status().stopped());
        EXPECT_EQ(response.p2p_response().lease_status().started_ops(), 0);
        EXPECT_EQ(response.p2p_response().lease_status().finished_ops(), 0);

        query->set_lease_operation(WRITE);
        EXPECT_FALSE(decode.executeFunction(request, response));
        EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
        EXPECT_FALSE(response.p2p_response().has_lease_status());

        if (writeback_enabled) {
            query->set_type(CANCEL_WRITE);
            ASSERT_TRUE(decode.executeFunction(request, response));
            query->set_type(QUERY_LEASE_STATUS);
            ASSERT_TRUE(decode.executeFunction(request, response));
            EXPECT_EQ(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
            ASSERT_TRUE(response.p2p_response().has_lease_status());
            EXPECT_TRUE(response.p2p_response().lease_status().sealed());
            EXPECT_TRUE(response.p2p_response().lease_status().stopped());
        }
        query->set_lease_operation(HANDLE_READ);
        EXPECT_FALSE(decode.executeFunction(request, response));
        EXPECT_EQ(response.p2p_response().error_code(), ErrorCodePB::INVALID_PARAMS);
    }
}

TEST_F(P2PConnectorTest, WriteCommandsAreDisabledByDefault) {
    FunctionRequestPB request;
    request.mutable_p2p_request()->set_type(HANDLE_WRITE);
    FunctionResponsePB response;
    EXPECT_FALSE(connector_->executeFunction(request, response));
    EXPECT_NE(response.p2p_response().error_message().find("disabled"), std::string::npos);

    auto decode = std::make_unique<P2PConnector>(createDecodeConfig(), mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(decode->init());
    request.mutable_p2p_request()->set_type(WRITE);
    EXPECT_FALSE(decode->executeFunction(request, response));
    EXPECT_NE(response.p2p_response().error_message().find("disabled"), std::string::npos);
}

TEST_F(P2PConnectorTest, EnabledWriteCommandsDispatchOnlyToMatchingRole) {
    for (const auto role : {RoleType::PREFILL, RoleType::DECODE}) {
        auto config                  = role == RoleType::PREFILL ? config_ : createDecodeConfig();
        config.p2p_writeback_enable  = true;
        config.tp_rank               = 1;
        config.worker_config.tp_rank = 1;
        auto connector               = std::make_unique<P2PConnector>(config, mock_layer_block_converter_, nullptr);
        ASSERT_TRUE(connector->init());
        FunctionRequestPB request;
        auto*             write = request.mutable_p2p_request();
        write->set_type(role == RoleType::PREFILL ? HANDLE_WRITE : WRITE);
        write->set_unique_key("empty_write_rank");
        write->set_deadline_ms(currentTimeMs() + 5000);
        write->set_transfer_timeout_ms(5000);
        FunctionResponsePB response;
        ASSERT_TRUE(connector->executeFunction(request, response));
        EXPECT_EQ(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);

        write->set_type(role == RoleType::PREFILL ? WRITE : HANDLE_WRITE);
        EXPECT_FALSE(connector->executeFunction(request, response));
        EXPECT_NE(response.p2p_response().error_message().find("does not match connector role"), std::string::npos);
        EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
    }
}

TEST_F(P2PConnectorTest, WriteByLayerTagReturnsFalseWhenWorkerRejectsDispatch) {
    auto resource = createValidKVCacheResource();
    const auto tag = resource->groupTags().at(0);
    resource->mutableBlockIds(tag).assign({NULL_BLOCK_IDX, NULL_BLOCK_IDX});

    EXPECT_FALSE(connector_->writeByLayerTag(0, tag, resource, 100, nullptr, currentTimeMs() + 5000, 0));
}

// 测试: stream_store_ 为 nullptr，返回 INTERNAL 错误
TEST_F(P2PConnectorTest, HandleRead_ReturnInternal_WhenStreamStoreIsNull) {
    auto connector = std::make_unique<P2PConnector>(config_, mock_layer_block_converter_, nullptr);

    // 2. 创建 request
    std::string unique_key  = "test_stream_store_null";
    int64_t     deadline_ms = currentTimeMs() + 5000;
    auto        request     = createValidStartLoadRequest(unique_key, deadline_ms);

    P2PConnectorStartLoadResponsePB response;
    connector->handleRead(request, response);

    EXPECT_NE(response.error_code(), ErrorCodePB::NONE_ERROR);
}

// 测试: waitForResourceEntry 超时，映射为 GENERATE_TIMEOUT
TEST_F(P2PConnectorTest, HandleRead_ReturnGenerateTimeout_WhenWaitResourceEntryTimeout) {
    // 1. 创建并初始化 P2PConnector（已在 SetUp 中完成）
    // 2. 不添加 resource entry 到 stream_store_
    // 3. 使用有效的相对预算，让资源等待实际超时。
    auto request = createValidStartLoadRequest("test_wait_timeout", currentTimeMs() + 5000);
    request.set_timeout_ms(20);
    connector_->streamStore()->requestDeadline(request.unique_key(), 5000);

    P2PConnectorStartLoadResponsePB response;
    connector_->handleRead(request, response);

    EXPECT_EQ(response.error_code(), transErrorCodeToRPC(ErrorCode::GENERATE_TIMEOUT));
}

TEST_F(P2PConnectorTest, StartLoadWaitsForGenerateStreamRegistration) {
    const std::string key     = "start-load-before-generate";
    auto              request = createValidStartLoadRequest(key, currentTimeMs() + 5000);
    request.set_no_transfer(true);
    std::promise<void> waiting;
    auto               started = waiting.get_future();
    std::atomic<bool>  signalled{false};
    auto               result = std::async(std::launch::async, [&] {
        P2PConnectorStartLoadResponsePB response;
        connector_->handleRead(request, response, [&] {
            if (!signalled.exchange(true)) {
                waiting.set_value();
            }
            return false;
        });
        return response;
    });
    ASSERT_EQ(started.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_EQ(result.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
    auto duplicate = request;
    duplicate.set_timeout_ms(10);
    P2PConnectorStartLoadResponsePB duplicate_response;
    connector_->handleRead(duplicate, duplicate_response);
    EXPECT_NE(duplicate_response.error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_EQ(duplicate_response.error_message(), "StartLoad already in progress for this key");

    auto stream = createGenerateStream(key, 5020, 5000);
    ASSERT_NE(connector_->asyncRead(createValidKVCacheResource(), createMockMeta(stream.get()), 0, 0), nullptr);
    PrefillResultStore::SideChannelData data;
    data.has_first_token = true;
    data.first_token_id  = 42;
    connector_->streamStore()->publishPrefillPayload(key, stream->deadlineMs(), std::move(data));
    ASSERT_EQ(result.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    const auto response = result.get();
    EXPECT_EQ(response.error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_EQ(response.payload().first_generate_token_id(), 42);
}

TEST_F(P2PConnectorTest, StartLoadRegistrationWaitExpiresWithoutCreatingRequestDeadline) {
    auto request = createValidStartLoadRequest("missing-registration", currentTimeMs() + 5000);
    request.set_timeout_ms(20);
    P2PConnectorStartLoadResponsePB response;
    connector_->handleRead(request, response);
    EXPECT_EQ(response.error_code(), transErrorCodeToRPC(ErrorCode::GENERATE_TIMEOUT));
    EXPECT_NE(response.error_message().find("registration"), std::string::npos);
    EXPECT_EQ(connector_->streamStore()->waitForRequestDeadline(request.unique_key(), currentTimeMs()), 0);
    EXPECT_FALSE(connector_->streamStore()->isMarkedCancelled(request.unique_key()));
    EXPECT_GT(connector_->streamStore()->requestDeadline(request.unique_key(), 5000), currentTimeMs());
    for (const auto& server : tp_broadcast_servers_) {
        EXPECT_EQ(server->service()->getBroadcastTpCallCount(), 0);
    }
}

TEST_F(P2PConnectorTest, StartLoadRegistrationWaitObservesRpcCancellation) {
    auto               request = createValidStartLoadRequest("cancel-registration", currentTimeMs() + 5000);
    std::promise<void> waiting;
    auto               started = waiting.get_future();
    std::atomic<bool>  signalled{false};
    std::atomic<bool>  cancelled{false};
    auto               result = std::async(std::launch::async, [&] {
        P2PConnectorStartLoadResponsePB response;
        connector_->handleRead(request, response, [&] {
            if (!signalled.exchange(true)) {
                waiting.set_value();
            }
            return cancelled.load();
        });
        return response;
    });
    ASSERT_EQ(started.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    cancelled = true;
    ASSERT_EQ(result.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_EQ(result.get().error_code(), transErrorCodeToRPC(ErrorCode::CANCELLED));
    EXPECT_EQ(connector_->streamStore()->waitForRequestDeadline(request.unique_key(), currentTimeMs()), 0);
    EXPECT_FALSE(connector_->streamStore()->isMarkedCancelled(request.unique_key()));
    EXPECT_GT(connector_->streamStore()->requestDeadline(request.unique_key(), 5000), currentTimeMs());
}

TEST_F(P2PConnectorTest, StartLoadRegistrationWaitDoesNotConsumeCommunicationBudget) {
    const std::string key    = "registration-load-budget";
    auto              stream = createGenerateStream(key, 5022, 5000);
    ASSERT_NE(connector_->asyncRead(createValidKVCacheResource(), createMockMeta(stream.get()), 0, 0), nullptr);
    PrefillResultStore::SideChannelData data;
    data.has_first_token = true;
    data.first_token_id  = 42;
    connector_->streamStore()->publishPrefillPayload(key, stream->deadlineMs(), std::move(data));
    auto request = createValidStartLoadRequest(key, currentTimeMs() + 5000);
    request.set_timeout_ms(20);
    request.set_handoff_timeout_ms(5000);
    request.set_no_transfer(true);
    std::promise<void> waiting;
    auto               started = waiting.get_future();
    std::promise<void> release;
    auto               gate = release.get_future().share();
    std::atomic<bool>  signalled{false};
    auto               result = std::async(std::launch::async, [&] {
        P2PConnectorStartLoadResponsePB response;
        connector_->handleRead(request, response, [&] {
            if (!signalled.exchange(true)) {
                waiting.set_value();
                gate.wait();
            }
            return false;
        });
        return response;
    });
    // Hold the registration wait past the communication budget.
    // Always release before a fatal assertion so async teardown cannot block on the gate.
    EXPECT_EQ(started.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_EQ(result.wait_for(std::chrono::milliseconds(40)), std::future_status::timeout);
    release.set_value();
    ASSERT_EQ(result.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    const auto response = result.get();
    EXPECT_EQ(response.error_code(), ErrorCodePB::NONE_ERROR) << response.error_message();
    EXPECT_EQ(response.payload().first_generate_token_id(), 42);
}

TEST_F(P2PConnectorTest, StartLoadUsesRegisteredRequestDeadlineWithoutRenewingIt) {
    auto       request  = createValidStartLoadRequest("short-request-deadline", currentTimeMs() + 5000);
    const auto deadline = connector_->streamStore()->requestDeadline(request.unique_key(), 30);
    auto       result   = std::async(std::launch::async, [&] {
        P2PConnectorStartLoadResponsePB response;
        connector_->handleRead(request, response);
        return response;
    });
    ASSERT_EQ(result.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_EQ(result.get().error_code(), transErrorCodeToRPC(ErrorCode::GENERATE_TIMEOUT));
    EXPECT_EQ(connector_->streamStore()->requestDeadline(request.unique_key(), 5000), 0);
    EXPECT_TRUE(connector_->streamStore()->isMarkedCancelled(request.unique_key()));
    EXPECT_EQ(connector_->streamStore()->storedRequestDeadlineMs(request.unique_key()), deadline);
}

TEST_F(P2PConnectorTest, HandleReadRejectsNonPositiveTransferTimeout) {
    auto request = createValidStartLoadRequest("test_expired_transfer", currentTimeMs() - 100);

    P2PConnectorStartLoadResponsePB response;
    connector_->handleRead(request, response);

    EXPECT_EQ(response.error_code(), transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
}

TEST_F(P2PConnectorTest, HandleReadRejectsEmptyUniqueKeyWithoutWaiting) {
    auto request = createValidStartLoadRequest("", currentTimeMs() + 5000);

    P2PConnectorStartLoadResponsePB response;
    const int64_t                   start_ms = currentTimeMs();
    connector_->handleRead(request, response);

    EXPECT_EQ(response.error_code(),
              transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
    EXPECT_LT(currentTimeMs() - start_ms, 100);
}

TEST_F(P2PConnectorTest, HandleReadRejectsPlanDigestMismatchBeforeResourceWait) {
    auto request = createValidStartLoadRequest("plan-digest-mismatch", currentTimeMs() + 5000, 2);
    connector_->streamStore()->requestDeadline(request.unique_key(), 5000);
    const auto prefill_digest = request.plan_digest();
    request.set_plan_digest(prefill_digest ^ (uint64_t{1} << 63));

    P2PConnectorStartLoadResponsePB response;
    bool resource_wait_reached = false;
    connector_->handleRead(request, response, [&] {
        resource_wait_reached = true;
        return true;
    });

    EXPECT_EQ(response.error_code(),
              transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
    EXPECT_NE(response.error_message().find("plan digest mismatch"), std::string::npos);
    EXPECT_NE(response.error_message().find("decode=" + std::to_string(request.plan_digest())), std::string::npos);
    EXPECT_NE(response.error_message().find("prefill=" + std::to_string(prefill_digest)), std::string::npos);
    EXPECT_FALSE(resource_wait_reached);
    EXPECT_TRUE(connector_->streamStore()->isMarkedCancelled(request.unique_key()));
    for (const auto& server : tp_broadcast_servers_) {
        EXPECT_EQ(server->service()->getBroadcastTpCallCount(), 0);
    }
}

TEST_F(P2PConnectorTest, HandleReadRejectsMissingPlanDigestBeforeResourceWait) {
    auto request = createValidStartLoadRequest("plan-digest-missing", currentTimeMs() + 5000, 2);
    ASSERT_NE(request.plan_digest(), 0);
    request.clear_plan_digest();

    P2PConnectorStartLoadResponsePB response;
    bool resource_wait_reached = false;
    connector_->handleRead(request, response, [&] {
        resource_wait_reached = true;
        return true;
    });

    EXPECT_EQ(response.error_code(),
              transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
    EXPECT_NE(response.error_message().find("plan digest mismatch"), std::string::npos);
    EXPECT_FALSE(resource_wait_reached);
    EXPECT_EQ(connector_->streamStore()->storedRequestDeadlineMs(request.unique_key()), -1);
}

TEST_F(P2PConnectorTest, HandleReadAcceptsMatchingPlanDigestBeforeResourceWait) {
    auto request = createValidStartLoadRequest("plan-digest-match", currentTimeMs() + 5000, 2);

    P2PConnectorStartLoadResponsePB response;
    bool resource_wait_reached = false;
    connector_->handleRead(request, response, [&] {
        resource_wait_reached = true;
        return true;
    });

    EXPECT_TRUE(resource_wait_reached);
    EXPECT_EQ(response.error_code(), transErrorCodeToRPC(ErrorCode::CANCELLED));
    EXPECT_NE(response.error_message().find("registration wait cancelled"), std::string::npos);
}

TEST_F(P2PConnectorTest, StartLoadUsesDecodeTpPlanWithMultiplePipelineStages) {
    TestRpcServer prefill_rpc(std::make_unique<TestRpcService>());
    ASSERT_TRUE(prefill_rpc.start());

    auto decode_config = createDecodeConfig().scheduler_config;
    decode_config.parallelism_config.pp_size = 2;
    const auto make_layout = [&](const auto& config, RoleType role, const std::vector<int>& stage_sizes) {
        P2PPipelineLayoutPB layout;
        const int tp_size = config.parallelism_config.tp_size;
        layout.set_worker_count(stage_sizes.size() * tp_size);
        int layer_index = 0;
        for (int layer_count : stage_sizes) {
            auto* stage = layout.add_stages();
            stage->set_main_layer_begin(layer_index);
            stage->set_main_layer_count(layer_count);
            for (int rank = 0; rank < tp_size; ++rank) {
                stage->add_worker_indices((layout.stages_size() - 1) * tp_size + rank);
            }
            const auto shards = ShardLayoutFactory::fromTopology(config.cache_config->mainTopology(),
                                                                 config.parallelism_config,
                                                                 role,
                                                                 config.cache_key_tokens_per_block);
            encodeP2PShardLayout(shards, stage->mutable_main_shards());
            for (int layer = 0; layer < layer_count; ++layer) {
                auto* metadata = stage->add_layers();
                for (const auto& tag : config.cache_config->mainTopology().layer(layer_index++).group_tags) {
                    metadata->add_tags(tag);
                }
            }
        }
        return layout.SerializeAsString();
    };
    auto prefill_config = config_;
    auto& prefill_scheduler_config = prefill_config.scheduler_config;
    prefill_scheduler_config.pipeline_layout = make_layout(prefill_scheduler_config, RoleType::PREFILL, {2});
    decode_config.pipeline_layout = make_layout(decode_config, RoleType::DECODE, {1, 1});
    connector_.reset();
    connector_ = std::make_unique<P2PConnector>(prefill_config, mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(connector_->init());
    decode_config.worker_addrs.clear();
    std::vector<std::unique_ptr<TestRpcServer>> second_stage;
    for (int rank = 0; rank < decode_config.parallelism_config.tp_size; ++rank) {
        auto worker = std::make_unique<TestRpcServer>(std::make_unique<TestRpcService>());
        ASSERT_TRUE(worker->start());
        decode_config.worker_grpc_addrs.push_back("127.0.0.1:" + std::to_string(worker->listenPort()));
        second_stage.push_back(std::move(worker));
    }
    for (size_t i = 0; i < decode_config.worker_grpc_addrs.size(); ++i) {
        const auto& grpc_addr = decode_config.worker_grpc_addrs[i];
        decode_config.worker_addrs.push_back("127.0.0.1:" + std::to_string(12345 + i)
                                             + grpc_addr.substr(grpc_addr.rfind(':')));
    }

    auto broadcast = std::make_shared<P2PBroadcastClient>(decode_config.worker_grpc_addrs,
                                                           decode_config.p2p_cancel_broadcast_timeout_ms);
    ASSERT_TRUE(broadcast->init());
    P2PSchedulerDecodeRead decode(decode_config, nullptr, broadcast);
    ASSERT_TRUE(decode.init("pp_plan_test"));

    const std::string key = "pp2-tp2-plan";
    auto stream = createGenerateStream(key, 5021, 10000);
    auto meta = createMockMeta(stream.get(), /*prefill_tp_size=*/2);
    meta->setPrefillAddr("127.0.0.1", prefill_rpc.listenPort());
    meta->setPrefillPipelineLayout(prefill_scheduler_config.pipeline_layout);
    auto resource = createValidKVCacheResource();
    auto read = decode.asyncRead(resource, meta, {0, -1});
    ASSERT_TRUE(read.ok()) << read.error_info.ToString();
    ASSERT_NE(read.context, nullptr);
    read.context->waitDone();
    ASSERT_TRUE(read.context->success());

    ASSERT_EQ(prefill_rpc.service()->getStartLoadCallCount(), 1);
    const auto request = prefill_rpc.service()->getLastStartLoadRequest();
    ASSERT_EQ(request.workers_size(), 4);

    const auto decode_plan = decode.planFor(/*prefill_tp_size=*/2, /*prefill_cp_size=*/1, key, prefill_scheduler_config.pipeline_layout);
    ASSERT_TRUE(decode_plan->ok());
    EXPECT_EQ(decode_plan->plan.routes.size(), 4u);
    for (int rank = 0; rank < request.workers_size(); ++rank) {
        EXPECT_EQ(decode_plan->plan.forDecodeRank(rank).size(), 1u);
    }
    ASSERT_EQ(request.plan_digest(), decode_plan->plan.digest());
    ASSERT_EQ(request.active_route_ids_size(), 4);

    ASSERT_NE(connector_->asyncRead(resource, meta, 0, 0), nullptr);
    PrefillResultStore::SideChannelData payload;
    payload.has_first_token = true;
    payload.first_token_id = 42;
    connector_->streamStore()->publishPrefillPayload(key, stream->deadlineMs(), std::move(payload));
    P2PConnectorStartLoadResponsePB response;
    connector_->handleRead(request, response);
    ASSERT_EQ(response.error_code(), ErrorCodePB::NONE_ERROR) << response.error_message();

    std::set<int> prefill_route_ids;
    for (const auto& worker : tp_broadcast_servers_) {
        const auto dispatched = worker->service()->getLastBroadcastTpRequest();
        EXPECT_EQ(dispatched.plan_digest(), request.plan_digest());
        for (const auto& route : dispatched.routes()) {
            EXPECT_GE(route.peer_index(), 0);
            EXPECT_LT(route.peer_index(), request.workers_size());
            prefill_route_ids.insert(route.route_id());
        }
    }
    EXPECT_EQ(prefill_route_ids, std::set<int>(request.active_route_ids().begin(), request.active_route_ids().end()));
}

TEST_F(P2PConnectorTest, HandleReadRejectsTailKeyPlanMismatchBeforeResourceWait) {
    auto request = createValidStartLoadRequest("plan-tail-mismatch", currentTimeMs() + 5000, 2);
    P2PSchedulerPrefillRead scheduler(config_.scheduler_config, nullptr, nullptr);
    const auto              result = scheduler.planFor(2, request.unique_key(), request.decode_pipeline_layout());
    ASSERT_NE(result, nullptr);
    ASSERT_TRUE(result->ok()) << result->error.ToString();
    auto decode_plan = result->plan;
    ASSERT_FALSE(decode_plan.routes.empty());
    ++decode_plan.routes[0].src_keys.tail_count;
    request.set_plan_digest(decode_plan.digest());

    P2PConnectorStartLoadResponsePB response;
    bool resource_wait_reached = false;
    connector_->handleRead(request, response, [&] {
        resource_wait_reached = true;
        return true;
    });

    EXPECT_EQ(response.error_code(),
              transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
    EXPECT_NE(response.error_message().find("plan digest mismatch"), std::string::npos);
    EXPECT_FALSE(resource_wait_reached);
}

// 测试: waitForResourceEntry 被取消，返回 CANCELLED 错误
TEST_F(P2PConnectorTest, HandleRead_ReturnCancelled_WhenWaitResourceEntryCancelled) {
    // 1. 创建并初始化 P2PConnector（已在 SetUp 中完成）
    // 2. 不添加 resource entry 到 stream_store_
    // 3. 调用 handleRead，使用 is_cancelled lambda 立即返回 true
    std::string unique_key  = "test_wait_cancelled";
    int64_t     deadline_ms = currentTimeMs() + 5000;
    auto        request     = createValidStartLoadRequest(unique_key, deadline_ms);

    std::atomic<bool> cancelled_flag(true);  // 立即设置为 true
    auto              is_cancelled = [&cancelled_flag]() { return cancelled_flag.load(); };

    P2PConnectorStartLoadResponsePB response;
    connector_->handleRead(request, response, is_cancelled);

    EXPECT_EQ(response.error_code(), transErrorCodeToRPC(ErrorCode::CANCELLED));
    EXPECT_NE(response.error_message().find("cancelled"), std::string::npos);
}

// 测试: scheduler_->sendKVCache 失败，返回 INTERNAL 错误
TEST_F(P2PConnectorTest, HandleRead_ReturnInternal_WhenSchedulerHandleReadFailed) {
    // 1. 创建并初始化 P2PConnector（已在 SetUp 中完成）
    // 2. 添加有效的 resource entry
    std::string unique_key  = "test_scheduler_handle_read_failed";
    int64_t     request_id  = 5003;
    int64_t     timeout_ms  = 5000;                          // timeout in milliseconds (relative)
    int64_t     deadline_ms = currentTimeMs() + timeout_ms;  // absolute deadline for request
    auto        resource    = createValidKVCacheResource(2, 2);
    auto        stream      = createGenerateStream(unique_key, request_id, timeout_ms);
    auto        meta        = createMockMeta(stream.get());
    connector_->asyncRead(resource, meta, 0, 0);

    // 3. 设置 TestRpcServer 返回失败（用于 scheduler_->sendKVCache）
    for (auto& server : tp_broadcast_servers_) {
        server->service()->setP2PResponseSuccess(false);
    }

    // 4. 创建 request
    auto request = createValidStartLoadRequest(unique_key, deadline_ms, 2);

    P2PConnectorStartLoadResponsePB response;
    connector_->handleRead(request, response);

    EXPECT_NE(response.error_code(), ErrorCodePB::NONE_ERROR);
}

// 测试: waitPrefillPayloadReady 超时（first token not found），返回 INTERNAL 错误
TEST_F(P2PConnectorTest, HandleRead_PrefillFailureInterruptsPendingWorkerRead) {
    const std::string key      = "prefill-execution-failure";
    auto              stream   = createGenerateStream(key, 5018, 60000);
    auto              resource = createValidKVCacheResource(2, 2);
    auto              meta     = createMockMeta(stream.get());
    ASSERT_NE(connector_->asyncRead(resource, meta, 0, 0), nullptr);
    for (auto& server : tp_broadcast_servers_) {
        server->service()->setP2PRequestSleepMillis(P2PConnectorBroadcastType::HANDLE_READ, 3000);
    }
    auto request = createValidStartLoadRequest(key, stream->deadlineMs(), 2);
    auto pending = std::async(std::launch::async, [&] {
        P2PConnectorStartLoadResponsePB response;
        connector_->handleRead(request, response);
        return response;
    });
    for (int i = 0;
         i < 200
         && tp_broadcast_servers_[0]->service()->getP2PRequestCallCount(P2PConnectorBroadcastType::HANDLE_READ) == 0;
         ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_GT(tp_broadcast_servers_[0]->service()->getP2PRequestCallCount(P2PConnectorBroadcastType::HANDLE_READ), 0);
    connector_->streamStore()->markTerminal(
        key, stream->deadlineMs(), P2PConnectorResourceStore::TerminalReason::FAILED);
    const auto status = pending.wait_for(std::chrono::seconds(1));
    EXPECT_EQ(status, std::future_status::ready);
    if (status != std::future_status::ready) {
        connector_->streamStore()->markCancelled(key, stream->deadlineMs());
    }
    EXPECT_NE(pending.get().error_code(), ErrorCodePB::NONE_ERROR);
}

TEST_F(P2PConnectorTest, HandleRead_ReturnInternal_WhenWaitSideChannelTimeout) {
    // 1. 添加有效的 resource entry
    std::string unique_key  = "test_wait_side_channel_timeout";
    int64_t     request_id  = 5004;
    int64_t     timeout_ms  = 5000;                          // timeout in milliseconds (relative)
    int64_t     deadline_ms = currentTimeMs() + timeout_ms;  // absolute deadline for request
    auto        resource    = createValidKVCacheResource(2, 2);
    auto        stream      = createGenerateStream(unique_key, request_id, timeout_ms);
    auto        meta        = createMockMeta(stream.get());
    connector_->asyncRead(resource, meta, 0, 0);

    // 2. 设置 TestRpcServer 返回成功（用于 scheduler_->sendKVCache）
    for (auto& server : tp_broadcast_servers_) {
        server->service()->setP2PResponseSuccess(true);
    }

    // 3. 创建 request
    auto request = createValidStartLoadRequest(unique_key, deadline_ms, 2);

    P2PConnectorStartLoadResponsePB response;
    connector_->handleRead(request, response);

    // 4. 由于没有调用 publishPrefillPayload，waitPrefillPayloadReady 会超时
    EXPECT_NE(response.error_code(), ErrorCodePB::NONE_ERROR);
}

TEST_F(P2PConnectorTest, ExecuteFunction_ReturnsError_WhenReadRequestHasMismatchedCacheKeysAndBlockIds) {
    auto decode_connector =
        std::make_unique<P2PConnector>(createDecodeConfig(), mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(decode_connector->init());

    FunctionRequestPB request;
    auto*             p2p_request = request.mutable_p2p_request();
    p2p_request->set_type(P2PConnectorBroadcastType::READ);
    p2p_request->set_request_id(6001);
    p2p_request->set_unique_key("malformed-read");
    p2p_request->set_deadline_ms(currentTimeMs() + 5000);
    p2p_request->set_transfer_timeout_ms(5000);
    p2p_request->set_request_deadline_ms(p2p_request->deadline_ms());

    auto* route = p2p_request->add_routes();
    route->set_route_id(0);
    route->set_cache_tag("group0");
    auto* layer_block = route->add_layer_blocks();
    layer_block->set_layer_id(3);
    layer_block->add_cache_keys(101);
    layer_block->add_cache_keys(102);
    layer_block->add_block_ids(7);

    FunctionResponsePB response;
    EXPECT_FALSE(decode_connector->executeFunction(request, response));
    ASSERT_TRUE(response.has_p2p_response());
    EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_NE(response.p2p_response().error_message().find("cache_keys size 2 != block_ids size 1"), std::string::npos);
}

TEST_F(P2PConnectorTest, ExecuteFunction_ReturnsError_WhenReadRouteHasNoLayerBlocks) {
    auto decode_connector =
        std::make_unique<P2PConnector>(createDecodeConfig(), mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(decode_connector->init());

    FunctionRequestPB request;
    auto* p2p_request = request.mutable_p2p_request();
    p2p_request->set_type(P2PConnectorBroadcastType::READ);
    p2p_request->set_unique_key("empty-route-read");
    p2p_request->set_deadline_ms(currentTimeMs() + 5000);
    p2p_request->set_transfer_timeout_ms(5000);
    p2p_request->set_request_deadline_ms(p2p_request->deadline_ms());
    // 「routes 为空」是权威的"本 worker 无任务"信号（见
    // ExecuteFunction_ReturnsOk_WhenCpEmptyProjectionIsExplicit）；但声明了 route 却不带
    // 任何 layer_blocks 仍是 malformed 请求。
    auto* route = p2p_request->add_routes();
    route->set_route_id(0);
    route->set_cache_tag("group0");

    FunctionResponsePB response;
    EXPECT_FALSE(decode_connector->executeFunction(request, response));
    EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_NE(response.p2p_response().error_message().find("no layer blocks"), std::string::npos);
}

TEST_F(P2PConnectorTest, ExecuteFunction_ReturnsOk_WhenCpEmptyProjectionIsExplicit) {
    auto cp_config                  = createDecodeConfig();
    cp_config.worker_config.cp_size = 2;
    auto cp_connector = std::make_unique<P2PConnector>(cp_config, mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(cp_connector->init());

    FunctionRequestPB request;
    auto*             p2p_request = request.mutable_p2p_request();
    p2p_request->set_type(P2PConnectorBroadcastType::READ);
    p2p_request->set_unique_key("explicit-empty-read");
    p2p_request->set_deadline_ms(currentTimeMs() + 5000);
    p2p_request->set_transfer_timeout_ms(5000);
    p2p_request->set_request_deadline_ms(p2p_request->deadline_ms());

    FunctionResponsePB response;
    EXPECT_TRUE(cp_connector->executeFunction(request, response));
    EXPECT_EQ(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
}

TEST_F(P2PConnectorTest, ExecuteFunction_ReturnsError_WhenCpEmptyProjectionHasNoBudget) {
    auto cp_config                  = createDecodeConfig();
    cp_config.worker_config.cp_size = 2;
    auto cp_connector = std::make_unique<P2PConnector>(cp_config, mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(cp_connector->init());

    FunctionRequestPB request;
    auto*             p2p_request = request.mutable_p2p_request();
    p2p_request->set_type(P2PConnectorBroadcastType::READ);
    p2p_request->set_unique_key("expired-empty-read");
    p2p_request->set_transfer_timeout_ms(0);
    p2p_request->set_deadline_ms(currentTimeMs() - 1);
    p2p_request->set_request_deadline_ms(p2p_request->deadline_ms());

    FunctionResponsePB response;
    EXPECT_FALSE(cp_connector->executeFunction(request, response));
    EXPECT_NE(response.p2p_response().error_message().find("expired P2P deadlines"), std::string::npos);
}

TEST_F(P2PConnectorTest, ExecuteFunction_ReturnsError_WhenReadRequestHasInvalidBlockId) {
    auto config = createDecodeConfig();
    GroupBase group;
    auto spec                       = std::make_shared<MHAKVCacheSpec>();
    spec->tag                       = "full";
    group.tag                       = "full";
    group.spec                      = std::move(spec);
    auto topology   = CacheTopology::create({std::move(group)}, {{0, {"full"}}});
    config.worker_config.cache_config    = test::shareTestCacheConfig(topology);
    auto connector = std::make_unique<P2PConnector>(config, mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(connector->init());

    FunctionRequestPB request;
    auto* p2p_request = request.mutable_p2p_request();
    p2p_request->set_type(P2PConnectorBroadcastType::READ);
    p2p_request->set_unique_key("invalid-block-read");
    p2p_request->set_deadline_ms(currentTimeMs() + 5000);
    p2p_request->set_transfer_timeout_ms(5000);
    p2p_request->set_request_deadline_ms(p2p_request->deadline_ms());
    auto* route = p2p_request->add_routes();
    route->set_route_id(0);
    route->set_cache_tag("full");
    auto* layer_block = route->add_layer_blocks();
    layer_block->set_layer_id(0);
    layer_block->set_cache_tag("full");
    layer_block->add_cache_keys(101);
    layer_block->add_block_ids(-2);

    FunctionResponsePB response;
    EXPECT_FALSE(connector->executeFunction(request, response));
    EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
}

TEST_F(P2PConnectorTest, ExecuteFunction_RejectsMismatchedRouteTagBeforeWorkerLookup) {
    auto config = createDecodeConfig();
    std::vector<GroupBase> groups;
    for (const std::string tag : {"full", "other"}) {
        GroupBase group;
        auto spec = std::make_shared<MHAKVCacheSpec>();
        spec->tag = tag;
        group.tag = tag;
        group.spec = std::move(spec);
        groups.push_back(std::move(group));
    }
    config.worker_config.cache_config =
        test::shareTestCacheConfig(CacheTopology::create(std::move(groups), {{0, {"full", "other"}}}));
    auto connector = std::make_unique<P2PConnector>(config, mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(connector->init());
    for (const std::string route_tag : {"other", "missing", ""}) {
        SCOPED_TRACE(route_tag);
        FunctionRequestPB request;
        auto* read = request.mutable_p2p_request();
        read->set_type(P2PConnectorBroadcastType::READ);
        read->set_unique_key("mismatched-route-tag");
        read->set_deadline_ms(currentTimeMs() + 5000);
        read->set_transfer_timeout_ms(5000);
        read->set_request_deadline_ms(read->deadline_ms());
        auto* route = read->add_routes();
        route->set_route_id(0);
        route->set_cache_tag(route_tag);
        auto* layer = route->add_layer_blocks();
        layer->set_layer_id(0);
        layer->set_cache_tag("full");
        layer->add_cache_keys(101);
        layer->add_block_ids(1);
        FunctionResponsePB response;
        EXPECT_FALSE(connector->executeFunction(request, response));
        EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
        EXPECT_NE(response.p2p_response().error_message().find("route cache tag does not match"), std::string::npos);
        // Rejection happens before registering read state or a target-write lease.
        EXPECT_TRUE(connector->decode_->read_worker_->read_tasks_.empty());
        EXPECT_TRUE(connector->decode_->read_worker_->lease_map_.empty());
    }
}

TEST_F(P2PConnectorTest, ExecuteFunction_ReturnsError_WhenReadRequestRepeatsLayerTag) {
    auto config = createDecodeConfig();
    GroupBase group;
    auto spec                       = std::make_shared<MHAKVCacheSpec>();
    spec->tag                       = "full";
    group.tag                       = "full";
    group.spec                      = std::move(spec);
    auto topology                   = CacheTopology::create({std::move(group)}, {{0, {"full"}}});
    config.worker_config.cache_config    = test::shareTestCacheConfig(topology);
    auto connector = std::make_unique<P2PConnector>(config, mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(connector->init());

    FunctionRequestPB request;
    auto* p2p_request = request.mutable_p2p_request();
    p2p_request->set_type(P2PConnectorBroadcastType::READ);
    p2p_request->set_unique_key("duplicate-layer-tag-read");
    p2p_request->set_deadline_ms(currentTimeMs() + 5000);
    p2p_request->set_transfer_timeout_ms(5000);
    p2p_request->set_request_deadline_ms(p2p_request->deadline_ms());
    auto* route = p2p_request->add_routes();
    route->set_route_id(0);
    route->set_cache_tag("full");
    for (int block_id = 1; block_id <= 2; ++block_id) {
        auto* layer_block = route->add_layer_blocks();
        layer_block->set_layer_id(0);
        layer_block->set_cache_tag("full");
        layer_block->add_cache_keys(100 + block_id);
        layer_block->add_block_ids(block_id);
    }

    FunctionResponsePB response;
    EXPECT_FALSE(connector->executeFunction(request, response));
    EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_NE(response.p2p_response().error_message().find("duplicate layer/tag"), std::string::npos);
}

TEST_F(P2PConnectorTest, DecodeReadUsesDraftModuleTopologyFromCacheConfig) {
    auto cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1, /*block_num=*/16, /*tokens_per_block=*/1,
                                                       DataType::TYPE_FP16);
    const auto draft_config =
        test::makeSimpleMhaCacheConfig(/*layer_num=*/1, /*block_num=*/16, /*tokens_per_block=*/1, DataType::TYPE_FP16);
    cache_config = ::rtp_llm::test::createCacheConfigWithModules(
        cache_config, {cache_config.topologyPtr(0), test::declareModuleScopedTags(draft_config.topology(0))});

    const auto main_tag  = cache_config.topology(0).groupTags().front();
    const auto draft_tag = cache_config.topology(1).groupTags().front();
    ASSERT_NE(main_tag, draft_tag);

    auto converter = std::make_shared<RecordingModuleLayerBlockConverter>();
    auto connector = std::make_unique<P2PConnector>(createDecodeConfig(cache_config), converter, nullptr);
    ASSERT_TRUE(connector->init());

    FunctionRequestPB request;
    auto*             p2p_request = request.mutable_p2p_request();
    p2p_request->set_type(P2PConnectorBroadcastType::READ);
    p2p_request->set_request_id(6101);
    p2p_request->set_unique_key("draft-module-topology-read");
    p2p_request->set_deadline_ms(currentTimeMs() + 5000);
    p2p_request->set_transfer_timeout_ms(50);
    p2p_request->set_request_deadline_ms(currentTimeMs() + 5000);
    for (const auto& tag : {main_tag, draft_tag}) {
        auto* route = p2p_request->add_routes();
        route->set_route_id(static_cast<int32_t>(p2p_request->routes_size() - 1));
        route->set_cache_tag(tag);
        route->set_partition_count(1);
        route->set_partition_id(0);
        route->set_slice_mode(static_cast<int32_t>(CpBlockSliceMode::NONE));
        route->set_slice_count(1);
        route->set_slice_index(0);
        auto* layer_block = route->add_layer_blocks();
        layer_block->set_layer_id(tag == main_tag ? 0 : 1);
        layer_block->set_cache_tag(tag);
        layer_block->add_cache_keys(tag == main_tag ? 101 : 102);
        layer_block->add_block_ids(0);
    }

    FunctionResponsePB response;
    connector->executeFunction(request, response);

    const auto calls = converter->conversionCalls();
    ASSERT_EQ(calls.size(), 2u);
    std::set<std::string> tags;
    for (const auto& call : calls) {
        EXPECT_EQ(call.layer_id, 0);
        tags.insert(call.cache_tag);
    }
    EXPECT_EQ(tags, (std::set<std::string>{main_tag, draft_tag}));
}

TEST_F(P2PConnectorTest, Rank1DoesNotInitializeRequestResourceStore) {
    auto rank1_config = config_;
    rank1_config.tp_rank = 1;
    rank1_config.worker_config.tp_rank = 1;
    auto rank1_connector =
        std::make_unique<P2PConnector>(rank1_config, mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(rank1_connector->init());

    EXPECT_EQ(rank1_connector->streamStore(), nullptr);

    auto resource = createValidKVCacheResource(2, 2);
    auto stream   = createGenerateStream("rank1-no-store", 6002, 5000);
    auto meta     = createMockMeta(stream.get());
    EXPECT_EQ(rank1_connector->asyncRead(resource, meta, 0, 0), nullptr);
}

TEST_F(P2PConnectorTest, CancelBeforeHandleReadRejectsLateRequest) {
    const int64_t     request_id          = 6004;
    const std::string unique_key          = "cancel-before-handle-read";
    const int64_t     deadline_ms         = currentTimeMs() + 5000;
    const int64_t     request_deadline_ms = currentTimeMs() + 10000;

    FunctionRequestPB cancel_request;
    auto*             cancel_p2p_request = cancel_request.mutable_p2p_request();
    cancel_p2p_request->set_type(P2PConnectorBroadcastType::CANCEL_HANDLE_READ);
    cancel_p2p_request->set_request_id(request_id);
    cancel_p2p_request->set_unique_key(unique_key);
    cancel_p2p_request->set_deadline_ms(deadline_ms);
    cancel_p2p_request->set_request_deadline_ms(request_deadline_ms);

    FunctionResponsePB cancel_response;
    EXPECT_TRUE(connector_->executeFunction(cancel_request, cancel_response));

    FunctionRequestPB handle_request;
    auto*             handle_p2p_request = handle_request.mutable_p2p_request();
    handle_p2p_request->set_type(P2PConnectorBroadcastType::HANDLE_READ);
    handle_p2p_request->set_transfer_timeout_ms(5000);
    handle_p2p_request->set_request_id(request_id);
    handle_p2p_request->set_unique_key(unique_key);
    handle_p2p_request->set_deadline_ms(deadline_ms);
    handle_p2p_request->set_request_deadline_ms(request_deadline_ms);
    auto* peer = handle_p2p_request->add_peer_workers();
    peer->set_ip("127.0.0.1");
    peer->set_cache_store_port(12345);
    auto* route = handle_p2p_request->add_routes();
    route->set_route_id(0);
    route->set_cache_tag("group0");
    route->set_peer_index(0);

    FunctionResponsePB handle_response;
    EXPECT_FALSE(connector_->executeFunction(handle_request, handle_response));
    EXPECT_EQ(handle_response.p2p_response().error_code(), transErrorCodeToRPC(ErrorCode::GENERATE_TIMEOUT));
}

// 测试: 成功场景，使用 publishPrefillPayload 机制，返回 OK, 验证 response 中包含了所有字段
// 注意：这个测试验证了 side-channel 机制的基本流程
// 1. asyncRead 注册 entry 到 stream_store
// 2. publishPrefillPayload 设置 side-channel data
// 3. handleRead -> waitAndStealResource -> waitPrefillPayloadAndFillResponse
// 4. waitPrefillPayloadAndFillResponse 消费已发布的 payload 并填充响应
TEST_F(P2PConnectorTest, HandleRead_ReturnOk_WithPublishedPrefillPayload) {
    // 1. 创建有效的 resource entry
    std::string unique_key  = "test_notify_side_channel_success";
    int64_t     request_id  = 5001;
    int64_t     timeout_ms  = 5000;                          // timeout in milliseconds (relative)
    int64_t     deadline_ms = currentTimeMs() + timeout_ms;  // absolute deadline for request
    auto        resource    = createValidKVCacheResource(2, 2);
    auto        stream      = createGenerateStream(unique_key, request_id, timeout_ms);
    auto        meta        = createMockMeta(stream.get());
    connector_->asyncRead(resource, meta, 0, 0);

    // 2. 设置 TestRpcServer 返回成功（用于 scheduler_->sendKVCache）
    for (auto& server : tp_broadcast_servers_) {
        server->service()->setP2PResponseSuccess(true);
    }

    // 3. 在调用 handleRead 之前，先调用 publishPrefillPayload
    //    payload 由 ResourceStore 校验后保存在 ResultStore，等待完成后再次校验并消费。
    PrefillResultStore::SideChannelData data;
    data.has_first_token  = true;
    data.first_token_id   = 12345;
    data.total_reuse_len  = 10;
    data.local_reuse_len  = 5;
    data.remote_reuse_len = 5;
    data.memory_reuse_len = 0;
    data.disk_reuse_len   = 3;
    data.propose_tokens   = {1001, 1002, 1003};
    data.position_ids     = {1, 2, 3, 4};
    data.propose_probs    = torch::tensor({0.25f, 0.75f});
    data.propose_hidden   = torch::tensor({1.0f, 2.0f});
    data.first_token_tensors.emplace("first_token_logits", torch::tensor({3.0f, 4.0f}));

    connector_->streamStore()->publishPrefillPayload(unique_key, stream->deadlineMs(), std::move(data));

    // 4. 创建 request 并调用 handleRead
    //    使用 num_workers = 1 简化测试
    auto request = createValidStartLoadRequest(unique_key, deadline_ms, 1);

    P2PConnectorStartLoadResponsePB response;
    connector_->handleRead(request, response);

    // 5. 验证响应
    EXPECT_EQ(response.error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_TRUE(response.payload().has_first_generate_token());
    EXPECT_EQ(response.payload().first_generate_token_id(), 12345);
    EXPECT_EQ(response.payload().total_reuse_len(), 10);
    EXPECT_EQ(response.payload().disk_reuse_len(), 3);
    ASSERT_EQ(response.payload().tensors().count("first_token_logits"), 1u);
    EXPECT_EQ(response.payload().tensors().at("first_token_logits").tensor().fp32_data().size(), 2 * sizeof(float));

    // 6. 验证 scheduler_->sendKVCache 被调用
    for (size_t i = 0; i < tp_broadcast_servers_.size(); ++i) {
        EXPECT_GE(tp_broadcast_servers_[i]->service()->getBroadcastTpCallCount(), 1);
    }
}

TEST_F(P2PConnectorTest, HandleRead_HoldsRank0RequestResourceUntilAllRanksReturn) {
    const std::string unique_key  = "test_request_resource_all_ranks";
    const int64_t     request_id  = 5013;
    const int64_t     timeout_ms  = 5000;
    const int64_t     deadline_ms = currentTimeMs() + timeout_ms;
    auto resource = createValidKVCacheResource(2, 2);
    std::weak_ptr<KVCacheResource> weak_resource = resource;
    auto stream = createGenerateStream(unique_key, request_id, timeout_ms);
    auto meta   = createMockMeta(stream.get());
    ASSERT_NE(connector_->asyncRead(resource, meta, 0, 0), nullptr);

    PrefillResultStore::SideChannelData data;
    data.has_first_token = true;
    data.first_token_id  = 12345;
    connector_->streamStore()->publishPrefillPayload(unique_key, stream->deadlineMs(), std::move(data));

    tp_broadcast_servers_[0]->service()->setSleepMillis(0);
    tp_broadcast_servers_[1]->service()->setSleepMillis(300);
    auto request = createValidStartLoadRequest(unique_key, deadline_ms, 1);
    auto handle_read_future = std::async(std::launch::async, [&]() {
        P2PConnectorStartLoadResponsePB response;
        connector_->handleRead(request, response);
        return response;
    });

    for (int i = 0;
         i < 100 && tp_broadcast_servers_[1]->service()->getP2PRequestCallCount(
                        P2PConnectorBroadcastType::HANDLE_READ) == 0;
         ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_GT(tp_broadcast_servers_[1]->service()->getP2PRequestCallCount(P2PConnectorBroadcastType::HANDLE_READ), 0);
    resource.reset();
    EXPECT_EQ(handle_read_future.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
    EXPECT_FALSE(weak_resource.expired());

    ASSERT_EQ(handle_read_future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    auto response = handle_read_future.get();
    EXPECT_EQ(response.error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_TRUE(weak_resource.expired());
}

TEST_F(P2PConnectorTest, HandleRead_TimeoutReleasesPrefillResourceAfterCancelBroadcast) {
    const std::string unique_key  = "test_prefill_timeout_resource_release";
    const int64_t     request_id  = 5014;
    const int64_t     timeout_ms  = 120;
    const int64_t     deadline_ms = currentTimeMs() + timeout_ms;
    auto resource = createValidKVCacheResource(2, 2);
    std::weak_ptr<KVCacheResource> weak_resource = resource;
    auto stream = createGenerateStream(unique_key, request_id, 5000);
    const int64_t request_deadline_ms = stream->deadlineMs();
    auto meta   = createMockMeta(stream.get());
    ASSERT_NE(connector_->asyncRead(resource, meta, 0, 0), nullptr);

    PrefillResultStore::SideChannelData data;
    data.has_first_token = true;
    data.first_token_id  = 12345;
    connector_->streamStore()->publishPrefillPayload(unique_key, request_deadline_ms, std::move(data));
    for (auto& server : tp_broadcast_servers_) {
        server->service()->setP2PRequestSleepMillis(P2PConnectorBroadcastType::HANDLE_READ, 300);
        server->service()->setP2PRequestSleepMillis(P2PConnectorBroadcastType::CANCEL_HANDLE_READ, 0);
    }

    auto request = createValidStartLoadRequest(unique_key, deadline_ms, 1);
    auto handle_read_future = std::async(std::launch::async, [&]() {
        P2PConnectorStartLoadResponsePB response;
        connector_->handleRead(request, response);
        return response;
    });
    for (int i = 0; i < 100 && tp_broadcast_servers_[0]->service()->getP2PRequestCallCount(
                                    P2PConnectorBroadcastType::HANDLE_READ) == 0;
         ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    resource.reset();
    EXPECT_FALSE(weak_resource.expired());

    ASSERT_EQ(handle_read_future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    auto response = handle_read_future.get();
    EXPECT_EQ(response.error_code(), transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_WORKER_HANDLE_READ_TIMEOUT));
    EXPECT_TRUE(weak_resource.expired());
    for (const auto& server : tp_broadcast_servers_) {
        for (int i = 0;
             i < 500
             && server->service()->getP2PRequestCallCount(P2PConnectorBroadcastType::CANCEL_HANDLE_READ) == 0;
             ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXPECT_GT(server->service()->getP2PRequestCallCount(P2PConnectorBroadcastType::CANCEL_HANDLE_READ), 0);
    }
}

TEST_F(P2PConnectorTest, HandleRead_NoTransferSkipsDataTransferAndReturnsSideChannel) {
    std::string unique_key  = "test_no_transfer";
    int64_t     request_id  = 5012;
    int64_t     timeout_ms  = 5000;
    auto        resource    = createValidKVCacheResource(2, 2);
    std::weak_ptr<KVCacheResource> weak_resource = resource;
    auto        stream      = createGenerateStream(unique_key, request_id, timeout_ms);
    const int64_t deadline_ms = stream->deadlineMs();
    auto        meta        = createMockMeta(stream.get());
    ASSERT_NE(connector_->asyncRead(resource, meta, 0, 0), nullptr);
    resource.reset();
    EXPECT_FALSE(weak_resource.expired());

    PrefillResultStore::SideChannelData data;
    data.has_first_token = true;
    data.first_token_id  = 34567;
    connector_->streamStore()->publishPrefillPayload(unique_key, stream->deadlineMs(), std::move(data));

    for (auto& server : tp_broadcast_servers_) {
        server->service()->resetCallCounts();
    }
    auto request = createValidStartLoadRequest(unique_key, deadline_ms, 1);
    request.set_no_transfer(true);
    request.clear_plan_digest();  // No KV transfer plan is required for the side-channel-only path.

    P2PConnectorStartLoadResponsePB response;
    connector_->handleRead(request, response);

    EXPECT_EQ(response.error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_TRUE(weak_resource.expired());
    EXPECT_TRUE(response.payload().has_first_generate_token());
    EXPECT_EQ(response.payload().first_generate_token_id(), 34567);
    for (const auto& server : tp_broadcast_servers_) {
        ASSERT_EQ(server->service()->getBroadcastTpCallCount(), 1);
        const auto broadcast_request = server->service()->getLastBroadcastTpRequest();
        EXPECT_EQ(broadcast_request.type(), P2PConnectorBroadcastType::HANDLE_READ_NO_TRANSFER);
        EXPECT_EQ(broadcast_request.layer_blocks_size(), 0);
    }
}

TEST_F(P2PConnectorTest, HandleRead_ReturnOk_WhenPrefillPayloadPublishedAfterSteal) {
    std::string unique_key  = "test_notify_side_channel_after_steal";
    int64_t     request_id  = 5011;
    int64_t     timeout_ms  = 5000;
    int64_t     deadline_ms = currentTimeMs() + timeout_ms;
    auto        resource    = createValidKVCacheResource(2, 2);
    auto        stream      = createGenerateStream(unique_key, request_id, timeout_ms);
    auto        meta        = createMockMeta(stream.get());
    connector_->asyncRead(resource, meta, 0, 0);

    for (auto& server : tp_broadcast_servers_) {
        server->service()->setP2PResponseSuccess(true);
        server->service()->resetCallCounts();
    }

    auto request = createValidStartLoadRequest(unique_key, deadline_ms, 1);

    auto handle_read_future = std::async(std::launch::async, [&]() {
        P2PConnectorStartLoadResponsePB response;
        connector_->handleRead(request, response);
        return response;
    });

    bool kv_cache_sent = false;
    for (int i = 0; i < 100; ++i) {
        if (tp_broadcast_servers_[0]->service()->getBroadcastTpCallCount() > 0) {
            kv_cache_sent = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_TRUE(kv_cache_sent);

    PrefillResultStore::SideChannelData data;
    data.has_first_token  = true;
    data.first_token_id   = 23456;
    data.total_reuse_len  = 12;
    data.local_reuse_len  = 4;
    data.remote_reuse_len = 8;
    connector_->streamStore()->publishPrefillPayload(unique_key, stream->deadlineMs(), std::move(data));

    auto status = handle_read_future.wait_for(std::chrono::seconds(2));
    ASSERT_EQ(status, std::future_status::ready);

    auto response = handle_read_future.get();
    EXPECT_EQ(response.error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_TRUE(response.payload().has_first_generate_token());
    EXPECT_EQ(response.payload().first_generate_token_id(), 23456);
    EXPECT_EQ(response.payload().total_reuse_len(), 12);
}

TEST_F(P2PConnectorTest, HandleRead_PreservesZeroFirstToken) {
    std::string unique_key  = "test_zero_token";
    int64_t     request_id  = 5002;
    int64_t     timeout_ms  = 5000;
    int64_t     deadline_ms = currentTimeMs() + timeout_ms;
    auto        resource    = createValidKVCacheResource(2, 2);
    auto        stream      = createGenerateStream(unique_key, request_id, timeout_ms);
    auto        meta        = createMockMeta(stream.get());
    auto        async_context = connector_->asyncRead(resource, meta, 0, 0);
    ASSERT_NE(async_context, nullptr);

    for (auto& server : tp_broadcast_servers_) {
        server->service()->setP2PResponseSuccess(true);
    }

    PrefillResultStore::SideChannelData data;
    data.has_first_token = true;
    data.first_token_id  = 0;
    connector_->streamStore()->publishPrefillPayload(unique_key, stream->deadlineMs(), std::move(data));

    auto request = createValidStartLoadRequest(unique_key, deadline_ms, 1);

    P2PConnectorStartLoadResponsePB response;
    connector_->handleRead(request, response);

    EXPECT_EQ(response.error_code(), ErrorCodePB::NONE_ERROR);
    EXPECT_TRUE(response.payload().has_first_generate_token());
    EXPECT_EQ(response.payload().first_generate_token_id(), 0);
}

}  // namespace rtp_llm

namespace rtp_llm {
TEST_F(P2PConnectorTest, ReadBroadcastUsesBudgetDespiteSourceClockSkew) {
    auto connector = std::make_unique<P2PConnector>(createDecodeConfig(), mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(connector->init());
    for (const int64_t skew_ms : {-3600000LL, 3600000LL}) {
        FunctionRequestPB request;
        auto* read = request.mutable_p2p_request();
        read->set_type(P2PConnectorBroadcastType::READ);
        read->set_unique_key("clock-skew-empty-projection");
        read->set_deadline_ms(currentTimeMs() + skew_ms + 5000);
        read->set_request_deadline_ms(read->deadline_ms() + 1000);
        read->set_transfer_timeout_ms(5000);
        FunctionResponsePB response;
        EXPECT_TRUE(connector->executeFunction(request, response));
        EXPECT_EQ(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
        // The source request identity remains unchanged by execution.
        EXPECT_EQ(read->request_deadline_ms(), read->deadline_ms() + 1000);
    }
}

TEST_F(P2PConnectorTest, ReadBroadcastRejectsInvalidBudgetAndSourceOrdering) {
    auto connector = std::make_unique<P2PConnector>(createDecodeConfig(), mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(connector->init());
    FunctionRequestPB request;
    auto* read = request.mutable_p2p_request();
    read->set_type(P2PConnectorBroadcastType::READ);
    read->set_unique_key("invalid-read-budget");
    read->set_deadline_ms(currentTimeMs() + 5000);
    read->set_request_deadline_ms(read->deadline_ms());
    for (const int64_t budget : {0LL, -1LL, 2147483648LL}) {
        read->set_transfer_timeout_ms(budget);
        FunctionResponsePB response;
        EXPECT_FALSE(connector->executeFunction(request, response));
        EXPECT_NE(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
    }
    read->set_transfer_timeout_ms(5000);
    read->set_request_deadline_ms(read->deadline_ms() - 1);
    FunctionResponsePB response;
    EXPECT_FALSE(connector->executeFunction(request, response));
}
TEST_F(P2PConnectorTest, EarlyCancelRetentionUsesReceiverClockAndKeepsReadStateIndependent) {
    auto config                                    = createDecodeConfig();
    config.worker_config.p2p_cancelled_keys_ttl_ms = 1000;
    auto connector = std::make_unique<P2PConnector>(config, mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(connector->init());
    for (const int64_t skew_ms : {-3600000LL, 3600000LL}) {
        FunctionRequestPB request;
        auto*             cancel = request.mutable_p2p_request();
        cancel->set_type(P2PConnectorBroadcastType::CANCEL_READ);
        const auto key = "cancel-clock-skew-" + std::to_string(skew_ms);
        cancel->set_unique_key(key);
        cancel->set_request_deadline_ms(currentTimeMs() + skew_ms + 5000);
        cancel->set_cancel_retention_ms(5000);
        const auto         before_ms = currentTimeMs();
        FunctionResponsePB response;
        EXPECT_TRUE(connector->executeFunction(request, response));
        EXPECT_EQ(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
        const auto                  after_ms = currentTimeMs();
        auto*                       worker   = connector->decode_->read_worker_.get();
        std::lock_guard<std::mutex> lock(worker->read_tasks_mutex_);
        const auto                  it = worker->pending_cancel_keys_.find(key);
        ASSERT_NE(it, worker->pending_cancel_keys_.end());
        EXPECT_GE(it->second, before_ms + 5000);
        EXPECT_LE(it->second, after_ms + 5000);
        EXPECT_TRUE(worker->read_tasks_.empty());
        EXPECT_TRUE(worker->lease_map_.empty());
    }
}

TEST_F(P2PConnectorTest, InvalidCancelRetentionStillRegistersBoundedLocalFence) {
    auto config                                    = createDecodeConfig();
    config.worker_config.p2p_cancelled_keys_ttl_ms = 1000;
    auto connector = std::make_unique<P2PConnector>(config, mock_layer_block_converter_, nullptr);
    ASSERT_TRUE(connector->init());
    for (const auto budget_ms : {int64_t{0}, int64_t{-1}, std::numeric_limits<int64_t>::max()}) {
        FunctionRequestPB request;
        auto*             cancel = request.mutable_p2p_request();
        cancel->set_type(P2PConnectorBroadcastType::CANCEL_READ);
        const auto key = "invalid-cancel-budget-" + std::to_string(budget_ms);
        cancel->set_unique_key(key);
        cancel->set_request_deadline_ms(std::numeric_limits<int64_t>::max());
        cancel->set_cancel_retention_ms(budget_ms);
        const auto         before_ms = currentTimeMs();
        FunctionResponsePB response;
        EXPECT_TRUE(connector->executeFunction(request, response));
        const auto                  after_ms = currentTimeMs();
        auto*                       worker   = connector->decode_->read_worker_.get();
        std::lock_guard<std::mutex> lock(worker->read_tasks_mutex_);
        const auto                  it = worker->pending_cancel_keys_.find(key);
        ASSERT_NE(it, worker->pending_cancel_keys_.end());
        EXPECT_GE(it->second, before_ms + 1000);
        EXPECT_LE(it->second, after_ms + 1000);
    }
}

TEST_F(P2PConnectorTest, PrefillBroadcastBudgetDoesNotInterpretSourceClock) {
    for (const auto type :
         {P2PConnectorBroadcastType::HANDLE_READ, P2PConnectorBroadcastType::HANDLE_READ_NO_TRANSFER}) {
        for (const int64_t skew_ms : {-3600000LL, 3600000LL}) {
            FunctionRequestPB request;
            auto*             handle = request.mutable_p2p_request();
            handle->set_type(type);
            handle->set_request_id(9100 + static_cast<int>(type) * 2 + (skew_ms > 0));
            handle->set_unique_key("prefill-clock-skew-" + std::to_string(handle->request_id()));
            handle->set_deadline_ms(currentTimeMs() + skew_ms + 5000);
            handle->set_request_deadline_ms(handle->deadline_ms() + 1000);
            handle->set_transfer_timeout_ms(5000);
            FunctionResponsePB response;
            EXPECT_TRUE(connector_->executeFunction(request, response));
            EXPECT_EQ(response.p2p_response().error_code(), ErrorCodePB::NONE_ERROR);
        }
    }
}

TEST_F(P2PConnectorTest, LayerBeforeStartLoadReanchorsHorizonWithoutChangingSourceIdentity) {
    auto resource = createValidKVCacheResource();
    auto store    = connector_->prefill_->read_worker_->getComputedBuffersStore();
    for (const int64_t skew_ms : {-3600000LL, 3600000LL}) {
        const auto request_id      = 9600 + (skew_ms > 0);
        const auto source_identity = currentTimeMs() + skew_ms + 60000;
        ASSERT_TRUE(connector_->writeByLayerTag(0, "group0", resource, request_id, nullptr, source_identity, -skew_ms));
        ASSERT_EQ(store->requestHorizon(request_id, source_identity), source_identity - skew_ms);
        // A later model pass must not renew the first publication's local budget.
        ASSERT_TRUE(
            connector_->writeByLayerTag(1, "group1", resource, request_id, nullptr, source_identity, -skew_ms + 10000));
        EXPECT_EQ(store->requestHorizon(request_id, source_identity), source_identity - skew_ms);
        EXPECT_FALSE(store->requestHorizon(request_id, source_identity + 1));
        const auto transfer_horizon = currentTimeMs() + 5000;
        ASSERT_EQ(store->activateRequestHorizon(request_id, transfer_horizon, source_identity), transfer_horizon);
        ASSERT_TRUE(
            connector_->writeByLayerTag(1, "group1", resource, request_id, nullptr, source_identity, -skew_ms + 10000, 1));
        EXPECT_EQ(store->requestHorizon(request_id, source_identity), transfer_horizon);
        store->removeBuffer(request_id, source_identity);
        ASSERT_TRUE(connector_->writeByLayerTag(0, "group0", resource, request_id, nullptr, source_identity, -skew_ms));
        EXPECT_FALSE(store->requestHorizon(request_id, source_identity));
        EXPECT_EQ(store->getBuffer(request_id, source_identity), nullptr);
    }
}

TEST_F(P2PConnectorTest, LayerClockOffsetRejectsOverflowAndMissingBusinessDeadline) {
    auto       resource = createValidKVCacheResource();
    const auto max_ms   = std::numeric_limits<int64_t>::max();
    EXPECT_FALSE(connector_->writeByLayerTag(0, "group0", resource, 9700, nullptr, max_ms, 0));
    EXPECT_FALSE(connector_->writeByLayerTag(0, "group0", resource, 9701, nullptr, max_ms - 1, 2));
    EXPECT_FALSE(
        connector_->writeByLayerTag(0, "group0", resource, 9702, nullptr, 1000, std::numeric_limits<int64_t>::min()));
}

}  // namespace rtp_llm
