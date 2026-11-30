#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if USING_CUDA
#include <cuda_runtime_api.h>
#endif

#include "autil/NetUtil.h"
#include "grpc++/grpc++.h"
#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/connector/p2p/LayerBlockConverter.h"
#include "rtp_llm/cpp/cache/connector/p2p/LayerBlockConverterImpl.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnector.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorConfig.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorResourceStore.h"
#include "rtp_llm/cpp/cache/connector/p2p/test/MockGenerateStream.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcRegionManager.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.grpc.pb.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

namespace rtp_llm {
namespace {

class LocalNodeRpcService final: public RpcService::Service {
public:
    void setConnector(P2PConnector* connector) {
        connector_.store(connector, std::memory_order_release);
    }

    ::grpc::Status ExecuteFunction(::grpc::ServerContext*     context,
                                   const ::FunctionRequestPB* request,
                                   ::FunctionResponsePB*      response) override {
        auto* connector = connector_.load(std::memory_order_acquire);
        if (!connector) {
            return ::grpc::Status(::grpc::StatusCode::UNAVAILABLE, "connector not ready");
        }
        if (context->IsCancelled()) {
            return ::grpc::Status(::grpc::StatusCode::CANCELLED, "request cancelled");
        }
        if (!connector->executeFunction(*request, *response)) {
            return ::grpc::Status(::grpc::StatusCode::INTERNAL, "executeFunction failed");
        }
        return ::grpc::Status::OK;
    }

    ::grpc::Status StartLoad(::grpc::ServerContext*                  context,
                             const ::P2PConnectorStartLoadRequestPB* request,
                             ::P2PConnectorStartLoadResponsePB*      response) override {
        auto* connector = connector_.load(std::memory_order_acquire);
        if (!connector) {
            return ::grpc::Status(::grpc::StatusCode::UNAVAILABLE, "connector not ready");
        }
        connector->handleRead(*request, *response, [context]() { return context->IsCancelled(); });
        return ::grpc::Status::OK;
    }

    ::grpc::Status GenerateStreamCall(::grpc::ServerContext*                     context,
                                      const ::GenerateInputPB*                   request,
                                      ::grpc::ServerWriter<::GenerateOutputsPB>* writer) override {
        (void)context;
        (void)request;
        (void)writer;
        return ::grpc::Status::OK;
    }

private:
    std::atomic<P2PConnector*> connector_{nullptr};
};

class LocalNodeRpcServer {
public:
    LocalNodeRpcServer(): service_(std::make_unique<LocalNodeRpcService>()) {}

    ~LocalNodeRpcServer() {
        shutdown();
    }

    bool start() {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &listen_port_);
        builder.RegisterService(service_.get());
        server_ = builder.BuildAndStart();
        return server_ != nullptr && listen_port_ > 0;
    }

    void shutdown() {
        if (server_) {
            service_->setConnector(nullptr);
            server_->Shutdown();
            server_->Wait();
            server_.reset();
        }
    }

    int port() const {
        return listen_port_;
    }

    LocalNodeRpcService* service() const {
        return service_.get();
    }

private:
    std::unique_ptr<LocalNodeRpcService> service_;
    std::unique_ptr<grpc::Server>        server_;
    int                                  listen_port_{0};
};

class ScopedRpcShutdown {
public:
    explicit ScopedRpcShutdown(LocalNodeRpcServer& server): server_(server) {}
    ~ScopedRpcShutdown() {
        server_.shutdown();
    }

private:
    LocalNodeRpcServer& server_;
};

P2PConnectorConfig makeRoleConfig(RoleType                                  role_type,
                                  const std::shared_ptr<const CacheTopology>& topology,
                                  size_t                                    tokens_per_block,
                                  const std::vector<std::string>&           worker_grpc_addrs,
                                  bool                                      cuda_ipc_mode,
                                  int                                       cache_store_listen_port = 0) {
    RuntimeConfig runtime_config;
    runtime_config.worker_grpc_addrs = worker_grpc_addrs;
    if (cache_store_listen_port > 0) {
        const std::string transfer_port = std::to_string(cache_store_listen_port + 1);
        for (const auto& grpc_addr : worker_grpc_addrs) {
            const auto colon = grpc_addr.rfind(':');
            if (colon != std::string::npos) {
                runtime_config.worker_addrs.push_back(grpc_addr.substr(0, colon) + ":" + transfer_port + ":"
                                                      + grpc_addr.substr(colon + 1));
            }
        }
    }

    CacheStoreConfig cache_store_config;
    cache_store_config.cache_store_rdma_mode        = false;
    cache_store_config.cache_store_cuda_ipc_mode    = cuda_ipc_mode;
    cache_store_config.messager_io_thread_count     = 2;
    cache_store_config.messager_worker_thread_count = 2;

    ParallelismConfig parallelism_config;
    parallelism_config.tp_size = 1;
    parallelism_config.tp_rank = 0;

    PDSepConfig pd_sep_config;
    pd_sep_config.role_type                 = role_type;
    pd_sep_config.cache_store_listen_port   = cache_store_listen_port;
    pd_sep_config.cache_store_rdma_mode     = false;
    pd_sep_config.cache_store_cuda_ipc_mode = cuda_ipc_mode;

    auto config = P2PConnectorConfig::create(runtime_config,
                                             cache_store_config,
                                             parallelism_config,
                                             pd_sep_config,
                                             static_cast<int>(topology->layers().size()),
                                             /*llm_kv_block_size_bytes=*/0);
    config.scheduler_config.topology                   = topology;
    config.worker_config.topology                      = topology;
    config.scheduler_config.cache_key_tokens_per_block = tokens_per_block;
    config.worker_config.cache_key_tokens_per_block    = tokens_per_block;
    config.scheduler_config.load_cache_timeout_ms      = 15000;
    config.worker_config.load_cache_timeout_ms         = 15000;
    return config;
}

#if USING_CUDA
DeviceBlockPoolPtr findPoolByTag(const CoordinatorCacheManager& mgr, const std::string& tag) {
    for (const auto& group : mgr.cacheGroups()) {
        if (group && group->tag() == tag) {
            return group->blockPool();
        }
    }
    return nullptr;
}

struct HybridAllocatedResource {
    KVCacheResourcePtr resource;
};

HybridAllocatedResource allocateHybridResource(const std::shared_ptr<CoordinatorCacheManager>& coord,
                                               const CacheConfig&                              cache_config,
                                               const std::string&                              full_tag,
                                               const std::string&                              linear_tag,
                                               const CacheKeysType&                            keys) {
    HybridAllocatedResource out;
    auto                    full_pool   = findPoolByTag(*coord, full_tag);
    auto                    linear_pool = findPoolByTag(*coord, linear_tag);
    EXPECT_NE(full_pool, nullptr);
    EXPECT_NE(linear_pool, nullptr);

    auto full_blocks = full_pool->malloc(keys.size()).value();
    full_pool->incRef(full_blocks);
    auto linear_block = linear_pool->malloc(1).value();
    linear_pool->incRef(linear_block);

    KVCacheResource source;
    source.initGroups(cache_config.topologyPtr());
    source.cacheKeys() = keys;
    source.mutableBlockIds(full_tag).assign(full_blocks);

    BlockIndicesType linear_indices(keys.size(), NULL_BLOCK_IDX);
    linear_indices.back() = linear_block.front();
    source.mutableBlockIds(linear_tag).assign(linear_indices);

    out.resource = coord->incrKVCacheRef(source, keys, /*is_connector=*/true);
    full_pool->decRef(full_blocks);
    linear_pool->decRef(linear_block);
    return out;
}

uint8_t expectedPatternByte(uint64_t seed, int layer_id, size_t block_pos, size_t part_idx, size_t byte_idx) {
    const uint64_t mix = seed ^ (static_cast<uint64_t>(layer_id + 1) * 0x9E3779B97F4A7C15ULL)
                         ^ (static_cast<uint64_t>(block_pos + 1) * 0xBF58476D1CE4E5B9ULL)
                         ^ (static_cast<uint64_t>(part_idx + 1) * 0x94D049BB133111EBULL)
                         ^ static_cast<uint64_t>(byte_idx);
    return static_cast<uint8_t>((mix ^ (mix >> 17) ^ (mix >> 33)) & 0xFFu);
}

void writeOrZeroResourceBlocks(int                                    device_id,
                               const std::shared_ptr<CoordinatorCacheManager>& coord,
                               const CacheTopology&                   topology,
                               const KVCacheResource&                 res,
                               bool                                   fill_pattern,
                               uint64_t                               seed) {
    ASSERT_EQ(cudaSetDevice(device_id), cudaSuccess);
    for (const auto& group : topology.groups()) {
        const auto& block_ids = res.blocks(group.tag);
        for (int layer_id : topology.layerIdsForGroup(group.tag)) {
            for (size_t pos = 0; pos < block_ids.size(); ++pos) {
                if (isNullBlockIdx(block_ids[pos])) {
                    continue;
                }
                const auto parts = coord->convertIndexToBuffer(layer_id, group.tag, block_ids[pos]);
                ASSERT_FALSE(parts.empty());
                for (size_t p = 0; p < parts.size(); ++p) {
                    const auto& bi = parts[p];
                    ASSERT_TRUE(bi.is_cuda);
                    if (fill_pattern) {
                        std::vector<uint8_t> host(bi.size_bytes);
                        for (size_t i = 0; i < bi.size_bytes; ++i) {
                            host[i] = expectedPatternByte(seed, layer_id, pos, p, i);
                        }
                        ASSERT_EQ(cudaMemcpy(bi.addr, host.data(), bi.size_bytes, cudaMemcpyHostToDevice), cudaSuccess);
                    } else {
                        ASSERT_EQ(cudaMemset(bi.addr, 0, bi.size_bytes), cudaSuccess);
                    }
                }
            }
        }
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

void verifyResourceBlocksEqual(int                                             src_dev,
                               const std::shared_ptr<CoordinatorCacheManager>& src_coord,
                               const KVCacheResource&                          src_res,
                               int                                             dst_dev,
                               const std::shared_ptr<CoordinatorCacheManager>& dst_coord,
                               const KVCacheResource&                          dst_res,
                               const CacheTopology&                            topology) {
    for (const auto& group : topology.groups()) {
        const auto& src_ids = src_res.blocks(group.tag);
        const auto& dst_ids = dst_res.blocks(group.tag);
        ASSERT_EQ(src_ids.size(), dst_ids.size());
        size_t active_checked = 0;
        for (int layer_id : topology.layerIdsForGroup(group.tag)) {
            for (size_t pos = 0; pos < src_ids.size(); ++pos) {
                if (isNullBlockIdx(src_ids[pos])) {
                    EXPECT_TRUE(isNullBlockIdx(dst_ids[pos])) << "group=" << group.tag << " pos=" << pos;
                    continue;
                }
                ASSERT_FALSE(isNullBlockIdx(dst_ids[pos])) << "group=" << group.tag << " pos=" << pos;
                const auto src_parts = src_coord->convertIndexToBuffer(layer_id, group.tag, src_ids[pos]);
                const auto dst_parts = dst_coord->convertIndexToBuffer(layer_id, group.tag, dst_ids[pos]);
                ASSERT_EQ(src_parts.size(), dst_parts.size());
                for (size_t p = 0; p < src_parts.size(); ++p) {
                    ASSERT_EQ(src_parts[p].size_bytes, dst_parts[p].size_bytes);
                    const size_t         bytes = src_parts[p].size_bytes;
                    std::vector<uint8_t> src_host(bytes, 0);
                    std::vector<uint8_t> dst_host(bytes, 0);
                    ASSERT_EQ(cudaSetDevice(src_dev), cudaSuccess);
                    ASSERT_EQ(cudaMemcpy(src_host.data(), src_parts[p].addr, bytes, cudaMemcpyDeviceToHost),
                              cudaSuccess);
                    ASSERT_EQ(cudaSetDevice(dst_dev), cudaSuccess);
                    ASSERT_EQ(cudaMemcpy(dst_host.data(), dst_parts[p].addr, bytes, cudaMemcpyDeviceToHost),
                              cudaSuccess);
                    EXPECT_EQ(std::memcmp(src_host.data(), dst_host.data(), bytes), 0)
                        << "byte mismatch in group=" << group.tag << " layer=" << layer_id << " pos=" << pos
                        << " part=" << p;
                }
                ++active_checked;
            }
        }
        if (group.policy.group_type == CacheGroupType::LINEAR) {
            EXPECT_EQ(active_checked, topology.layerIdsForGroup(group.tag).size());
        } else {
            EXPECT_EQ(active_checked, topology.layerIdsForGroup(group.tag).size() * src_ids.size());
        }
    }
}
#endif

}  // namespace

class P2PConnectorBidirectionalTest: public ::testing::Test {
protected:
    void SetUp() override {
        rtp_llm::initLogger();
        rtp_llm::initKmonitorFactory();
    }
};

class RoleInitMockConverter final: public LayerBlockConverter {
public:
    std::vector<BlockInfo> convertIndexToBuffer(int, const std::string&, int, int, int) const override {
        return {};
    }

    std::vector<std::pair<BlockInfo, size_t>> getAllBuffers() const override {
        return {};
    }
};

TEST_F(P2PConnectorBidirectionalTest, InitRolesBidirectionalAndInvalid) {
    const auto topology  = test::makeTestCacheTopology(/*group_num=*/2, /*layer_num=*/2, {{0}, {1}});
    auto       converter = std::make_shared<RoleInitMockConverter>();

    {
        LocalNodeRpcServer rpc;
        ASSERT_TRUE(rpc.start());
        const auto cfg = makeRoleConfig(
            RoleType::PDFUSION, topology, 1, {"127.0.0.1:" + std::to_string(rpc.port())}, /*cuda_ipc_mode=*/false);
        auto connector = std::make_unique<P2PConnector>(cfg, converter, nullptr);
        ASSERT_TRUE(connector->init());
        EXPECT_TRUE(connector->isBidirectional());
        EXPECT_NE(connector->streamStore(), nullptr);
        rpc.shutdown();
    }

    for (RoleType role : {RoleType::PREFILL, RoleType::DECODE}) {
        LocalNodeRpcServer rpc;
        ASSERT_TRUE(rpc.start());
        const auto cfg =
            makeRoleConfig(role, topology, 1, {"127.0.0.1:" + std::to_string(rpc.port())}, /*cuda_ipc_mode=*/false);
        auto connector = std::make_unique<P2PConnector>(cfg, converter, nullptr);
        ASSERT_TRUE(connector->init());
        EXPECT_FALSE(connector->isBidirectional());
        rpc.shutdown();
    }

    {
        LocalNodeRpcServer rpc;
        ASSERT_TRUE(rpc.start());
        const auto cfg = makeRoleConfig(
            RoleType::VIT, topology, 1, {"127.0.0.1:" + std::to_string(rpc.port())}, /*cuda_ipc_mode=*/false);
        auto connector = std::make_unique<P2PConnector>(cfg, converter, nullptr);
        EXPECT_FALSE(connector->init());
        rpc.shutdown();
    }
}

TEST_F(P2PConnectorBidirectionalTest, BidirectionalHybridKvPlusLinearMigrationAndResourceStore) {
#if !USING_CUDA
    GTEST_SKIP() << "Built without USING_CUDA";
#else
    if (!transfer::cuda_ipc::CudaIpcRegionManager::isCudaAvailable()) {
        GTEST_SKIP() << "No CUDA device available";
    }

    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    const int dev_a = 0;
    int       dev_b = 0;
    if (device_count >= 2) {
        int can_ab = 0;
        int can_ba = 0;
        if (cudaDeviceCanAccessPeer(&can_ab, 1, 0) == cudaSuccess && can_ab == 1
            && cudaDeviceCanAccessPeer(&can_ba, 0, 1) == cudaSuccess && can_ba == 1) {
            dev_b = 1;
        }
    }

    constexpr size_t kTokensPerBlock = 4;
    auto             cache_config    = test::makeSimpleHybridMhaCacheConfig(/*layer_num=*/4,
                                                             /*block_num=*/20,
                                                             kTokensPerBlock,
                                                             DataType::TYPE_FP16,
                                                             /*group_layer_num=*/2,
                                                             /*local_head_num_kv=*/2,
                                                             /*size_per_head=*/16);
    const auto       topology        = cache_config.topologyPtr();
    ASSERT_NE(topology, nullptr);

    std::string full_tag;
    std::string linear_tag;
    for (const auto& group : topology->groups()) {
        if (group.policy.group_type == CacheGroupType::LINEAR) {
            linear_tag = group.tag;
        } else if (group.policy.group_type == CacheGroupType::FULL) {
            full_tag = group.tag;
        }
    }
    ASSERT_FALSE(full_tag.empty());
    ASSERT_FALSE(linear_tag.empty());

    ASSERT_EQ(cudaSetDevice(dev_a), cudaSuccess);
    auto coord_a = std::make_shared<CoordinatorCacheManager>(cache_config, AllocationType::DEVICE);
    coord_a->setUseDeviceMallocBlockPool(true);
    ASSERT_TRUE(coord_a->init());
    auto converter_a = std::make_shared<LayerBlockConverterImpl>(coord_a);

    ASSERT_EQ(cudaSetDevice(dev_b), cudaSuccess);
    auto coord_b = std::make_shared<CoordinatorCacheManager>(cache_config, AllocationType::DEVICE);
    coord_b->setUseDeviceMallocBlockPool(true);
    ASSERT_TRUE(coord_b->init());
    auto converter_b = std::make_shared<LayerBlockConverterImpl>(coord_b);

    LocalNodeRpcServer rpc_a;
    LocalNodeRpcServer rpc_b;
    ASSERT_TRUE(rpc_a.start());
    ASSERT_TRUE(rpc_b.start());

    uint16_t cache_port_a = autil::NetUtil::randomPort();
    while (cache_port_a >= 65530) {
        cache_port_a = autil::NetUtil::randomPort();
    }
    uint16_t cache_port_b = autil::NetUtil::randomPort();
    for (int tries = 0; tries < 64
                            && (cache_port_b >= 65530
                                || std::abs(static_cast<int>(cache_port_b) - static_cast<int>(cache_port_a)) < 4);
         ++tries) {
        cache_port_b = autil::NetUtil::randomPort();
    }
    ASSERT_GE(std::abs(static_cast<int>(cache_port_b) - static_cast<int>(cache_port_a)), 4);

    const auto cfg_a = makeRoleConfig(RoleType::PDFUSION,
                                      topology,
                                      kTokensPerBlock,
                                      {"127.0.0.1:" + std::to_string(rpc_a.port())},
                                      true,
                                      static_cast<int>(cache_port_a));
    const auto cfg_b = makeRoleConfig(RoleType::PDFUSION,
                                      topology,
                                      kTokensPerBlock,
                                      {"127.0.0.1:" + std::to_string(rpc_b.port())},
                                      true,
                                      static_cast<int>(cache_port_b));

    auto              node_a = std::make_unique<P2PConnector>(cfg_a, converter_a, nullptr);
    auto              node_b = std::make_unique<P2PConnector>(cfg_b, converter_b, nullptr);
    ScopedRpcShutdown shutdown_guard_a(rpc_a);
    ScopedRpcShutdown shutdown_guard_b(rpc_b);
    ASSERT_TRUE(node_a->init());
    ASSERT_TRUE(node_b->init());
    ASSERT_TRUE(node_a->isBidirectional());
    ASSERT_TRUE(node_b->isBidirectional());
    rpc_a.service()->setConnector(node_a.get());
    rpc_b.service()->setConnector(node_b.get());

    // Local IPC pool handles are exported once at backend init/registration.
    EXPECT_FALSE(node_a->streamStore()->getLocalIpcPoolHandles().empty());
    EXPECT_FALSE(node_b->streamStore()->getLocalIpcPoolHandles().empty());

    // Direction 1: Node A -> Node B stateless pull (4 Full KV blocks + 1 Linear tail block).
    {
        const CacheKeysType keys_ab{1001, 1002, 1003, 1004};
        auto                src_alloc = allocateHybridResource(coord_a, cache_config, full_tag, linear_tag, keys_ab);
        auto                dst_alloc = allocateHybridResource(coord_b, cache_config, full_tag, linear_tag, keys_ab);
        ASSERT_NE(src_alloc.resource, nullptr);
        ASSERT_NE(dst_alloc.resource, nullptr);

        writeOrZeroResourceBlocks(dev_a, coord_a, *topology, *src_alloc.resource, /*fill_pattern=*/true, 0x11112222ULL);
        writeOrZeroResourceBlocks(dev_b, coord_b, *topology, *dst_alloc.resource, /*fill_pattern=*/false, 0);

        const int64_t deadline_ms = currentTimeMs() + 15000;
        auto          meta_a      = std::make_shared<MockMeta>();
        meta_a->setRequestId(101);
        meta_a->setUniqueKey("migrate-a-to-b");
        meta_a->setDeadlineMs(deadline_ms);

        auto pub_ctx = node_a->publishCachedResource(src_alloc.resource, meta_a);
        ASSERT_NE(pub_ctx, nullptr);
        ASSERT_TRUE(pub_ctx->success()) << pub_ctx->errorInfo().ToString();

        P2PConnector::PullCachedBlocksRequest pull_req;
        pull_req.request_id           = 201;
        pull_req.unique_key           = "migrate-a-to-b";
        pull_req.peer_ip              = "127.0.0.1";
        pull_req.peer_rpc_port        = static_cast<uint32_t>(rpc_a.port());
        pull_req.peer_tp_size         = 1;
        pull_req.peer_cp_size         = 1;
        pull_req.peer_role            = RoleType::PDFUSION;
        pull_req.deadline_ms          = deadline_ms;
        pull_req.start_block_index    = 0;
        pull_req.block_num            = -1;
        pull_req.require_first_token  = false;
        pull_req.decode_needs_compute = true;
        pull_req.resource             = dst_alloc.resource;
        pull_req.meta                 = nullptr;

        auto pull_ctx = node_b->pullCachedBlocks(pull_req);
        ASSERT_NE(pull_ctx, nullptr);
        pull_ctx->waitDone();
        ASSERT_TRUE(pull_ctx->success()) << pull_ctx->errorInfo().ToString();

        verifyResourceBlocksEqual(
            dev_a, coord_a, *src_alloc.resource, dev_b, coord_b, *dst_alloc.resource, *topology);
        // Verify P2PConnectorResourceStore stores peer IPC pool handles cleanly.
        node_b->streamStore()->registerPeerIpcPoolHandles(
            "127.0.0.1:" + std::to_string(rpc_a.port()), node_a->streamStore()->getLocalIpcPoolHandles());
        EXPECT_EQ(node_b->streamStore()->getPeerIpcPoolHandles("127.0.0.1:" + std::to_string(rpc_a.port())).size(),
                  node_a->streamStore()->getLocalIpcPoolHandles().size());
    }

    // Direction 2: Reverse migration Node B -> Node A on the exact same PDFUSION connectors.
    {
        const CacheKeysType keys_ba{2001, 2002, 2003, 2004, 2005};
        auto                src_alloc = allocateHybridResource(coord_b, cache_config, full_tag, linear_tag, keys_ba);
        auto                dst_alloc = allocateHybridResource(coord_a, cache_config, full_tag, linear_tag, keys_ba);
        ASSERT_NE(src_alloc.resource, nullptr);
        ASSERT_NE(dst_alloc.resource, nullptr);

        writeOrZeroResourceBlocks(dev_b, coord_b, *topology, *src_alloc.resource, /*fill_pattern=*/true, 0xCAFEBABEULL);
        writeOrZeroResourceBlocks(dev_a, coord_a, *topology, *dst_alloc.resource, /*fill_pattern=*/false, 0);

        const int64_t deadline_ms = currentTimeMs() + 15000;
        auto          meta_b      = std::make_shared<MockMeta>();
        meta_b->setRequestId(301);
        meta_b->setUniqueKey("migrate-b-to-a");
        meta_b->setDeadlineMs(deadline_ms);

        auto pub_ctx = node_b->publishCachedResource(src_alloc.resource, meta_b);
        ASSERT_NE(pub_ctx, nullptr);
        ASSERT_TRUE(pub_ctx->success()) << pub_ctx->errorInfo().ToString();

        auto meta_a = std::make_shared<MockMeta>();
        meta_a->setRequestId(401);
        meta_a->setUniqueKey("migrate-b-to-a");
        meta_a->setDeadlineMs(deadline_ms);
        meta_a->setPrefillAddr("127.0.0.1", static_cast<uint32_t>(rpc_b.port()));
        meta_a->setPrefillTpSize(1);
        meta_a->setPrefillCpSize(1);
        meta_a->setDecodeNeedsCompute(true);
        meta_a->setRequireFirstToken(false);

        P2PConnector::PullCachedBlocksRequest pull_req;
        pull_req.request_id           = 401;
        pull_req.unique_key           = "migrate-b-to-a";
        pull_req.peer_ip              = "127.0.0.1";
        pull_req.peer_rpc_port        = static_cast<uint32_t>(rpc_b.port());
        pull_req.peer_tp_size         = 1;
        pull_req.peer_cp_size         = 1;
        pull_req.peer_role            = RoleType::PDFUSION;
        pull_req.deadline_ms          = deadline_ms;
        pull_req.start_block_index    = 0;
        pull_req.block_num            = -1;
        pull_req.require_first_token  = false;
        pull_req.decode_needs_compute = true;
        pull_req.resource             = dst_alloc.resource;
        pull_req.meta                 = meta_a;

        auto pull_ctx = node_a->pullCachedBlocks(pull_req);
        ASSERT_NE(pull_ctx, nullptr);
        pull_ctx->waitDone();
        ASSERT_TRUE(pull_ctx->success()) << pull_ctx->errorInfo().ToString();

        verifyResourceBlocksEqual(
            dev_b, coord_b, *src_alloc.resource, dev_a, coord_a, *dst_alloc.resource, *topology);
        node_a->streamStore()->registerPeerIpcPoolHandles(
            "127.0.0.1:" + std::to_string(rpc_b.port()), node_b->streamStore()->getLocalIpcPoolHandles());
        EXPECT_EQ(node_a->streamStore()->getPeerIpcPoolHandles("127.0.0.1:" + std::to_string(rpc_b.port())).size(),
                  node_b->streamStore()->getLocalIpcPoolHandles().size());
    }

    rpc_a.shutdown();
    rpc_b.shutdown();
    node_a.reset();
    node_b.reset();
    converter_a.reset();
    converter_b.reset();
    coord_a.reset();
    coord_b.reset();
#endif
}

}  // namespace rtp_llm
