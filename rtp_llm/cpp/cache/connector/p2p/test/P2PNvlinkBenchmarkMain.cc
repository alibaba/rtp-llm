#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#if USING_CUDA
#include <cuda_runtime_api.h>
#endif

#include "grpc++/grpc++.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/connector/p2p/LayerBlockConverterImpl.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnector.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorConfig.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorResourceStore.h"
#include "rtp_llm/cpp/cache/connector/p2p/test/MockGenerateStream.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferBackendConfig.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferBackendFactory.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/Types.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcKVCacheReceiver.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcKVCacheSender.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.grpc.pb.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

namespace {

bool writeAll(int fd, const std::string& msg) {
    size_t sent = 0;
    while (sent < msg.size()) {
        const ssize_t n = write(fd, msg.data() + sent, msg.size() - sent);
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool readLineFd(int fd, std::string* out) {
    out->clear();
    char ch = 0;
    while (true) {
        const ssize_t n = read(fd, &ch, 1);
        if (n <= 0) {
            return !out->empty();
        }
        if (ch == '\n') {
            return true;
        }
        out->push_back(ch);
    }
}

uint64_t patternWord(uint64_t seed, size_t word_idx) {
    uint64_t z = seed ^ (static_cast<uint64_t>(word_idx) * 0x9E3779B97F4A7C15ULL);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

#if USING_CUDA
class BenchmarkRpcService final: public ::RpcService::Service {
public:
    void setConnector(rtp_llm::P2PConnector* connector) {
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
            return ::grpc::Status(::grpc::StatusCode::CANCELLED, "cancelled");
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
    std::atomic<rtp_llm::P2PConnector*> connector_{nullptr};
};

class BenchmarkRpcServer {
public:
    BenchmarkRpcServer(): service_(std::make_unique<BenchmarkRpcService>()) {}
    ~BenchmarkRpcServer() {
        shutdown();
    }

    bool start(int port) {
        grpc::ServerBuilder builder;
        builder.SetMaxReceiveMessageSize(64 * 1024 * 1024);
        builder.SetMaxSendMessageSize(64 * 1024 * 1024);
        builder.AddListeningPort("127.0.0.1:" + std::to_string(port), grpc::InsecureServerCredentials());
        builder.RegisterService(service_.get());
        server_ = builder.BuildAndStart();
        return server_ != nullptr;
    }

    void shutdown() {
        if (server_) {
            service_->setConnector(nullptr);
            server_->Shutdown();
            server_->Wait();
            server_.reset();
        }
    }

    BenchmarkRpcService* service() const {
        return service_.get();
    }

private:
    std::unique_ptr<BenchmarkRpcService> service_;
    std::unique_ptr<grpc::Server>        server_;
};

struct BenchmarkParams {
    int      dev_a                 = 0;
    int      dev_b                 = 1;
    int      base_port             = 31100;
    size_t   full_layers           = 16;
    size_t   linear_layers         = 48;
    size_t   full_blocks           = 1600;  // 1600 * 64 = 102,400 tokens (~100K)
    size_t   tokens_per_block      = 64;
    uint32_t full_kv_heads         = 6;
    uint32_t full_head_dim         = 128;
    size_t   direct_kv_blocks      = 100000;
    size_t   direct_kv_block_bytes = 50176;      // 100,000 * 50,176 = 5,017,600,000 B
    size_t   direct_linear_bytes   = 102400000;  // + 102,400,000 B = 5,120,000,000 B (5.120 GB)
    int      warmup_rounds         = 1;
    int      measure_rounds        = 3;
};

rtp_llm::CacheConfig buildQwen38LikeHybridCacheConfig(const BenchmarkParams& p,
                                                       std::string*           full_tag_out,
                                                       std::string*           linear_tag_out) {
    rtp_llm::ModelConfig model_cfg;
    model_cfg.num_layers                   = static_cast<int64_t>(p.linear_layers + p.full_layers);
    model_cfg.max_seq_len                  = static_cast<int64_t>((p.full_blocks + 16) * p.tokens_per_block);
    model_cfg.hidden_size                  = 4096;
    model_cfg.vocab_size                   = 151936;
    model_cfg.data_type                    = rtp_llm::DataType::TYPE_FP16;
    model_cfg.attn_config.head_num         = p.full_kv_heads * 4;
    model_cfg.attn_config.kv_head_num      = p.full_kv_heads;
    model_cfg.attn_config.size_per_head    = p.full_head_dim;
    model_cfg.attn_config.tokens_per_block = p.tokens_per_block;
    model_cfg.attn_config.use_mla          = false;
    model_cfg.attn_config.kv_cache_dtype   = rtp_llm::KvCacheDataType::BASE;

    model_cfg.linear_attention_config.linear_conv_kernel_dim = 4;
    model_cfg.linear_attention_config.linear_key_head_dim    = 128;
    model_cfg.linear_attention_config.linear_value_head_dim  = 128;
    model_cfg.linear_attention_config.linear_num_key_heads   = 16;
    model_cfg.linear_attention_config.linear_num_value_heads = 32;

    model_cfg.hybrid_attention_config.enable_hybrid_attention = true;
    model_cfg.hybrid_attention_config.hybrid_attention_types.clear();
    model_cfg.kv_cache_spec_descs.assign(static_cast<size_t>(model_cfg.num_layers), {});
    for (size_t i = 0; i < p.linear_layers; ++i) {
        model_cfg.hybrid_attention_config.hybrid_attention_types.push_back(rtp_llm::HybridAttentionType::LINEAR);
        model_cfg.kv_cache_spec_descs[i].push_back(
            rtp_llm::KVCacheSpecDesc{"linear", rtp_llm::KVCacheSpecType::LinearAttention});
    }
    for (size_t i = 0; i < p.full_layers; ++i) {
        model_cfg.hybrid_attention_config.hybrid_attention_types.push_back(rtp_llm::HybridAttentionType::NONE);
        model_cfg.kv_cache_spec_descs[p.linear_layers + i].push_back(
            rtp_llm::KVCacheSpecDesc{"full", rtp_llm::KVCacheSpecType::MultiHeadAttention});
    }

    rtp_llm::ParallelismConfig parallelism_cfg;
    parallelism_cfg.tp_size = 1;
    parallelism_cfg.tp_rank = 0;

    rtp_llm::KVCacheConfig kv_cfg;
    kv_cfg.test_block_num = static_cast<int64_t>(p.full_blocks + 8);

    auto cache_cfg = rtp_llm::CacheConfigCreator::createConfig(model_cfg, parallelism_cfg, kv_cfg);
    cache_cfg =
        rtp_llm::test::finalizeCacheConfig(std::move(cache_cfg), static_cast<size_t>(kv_cfg.test_block_num));

    auto groups = cache_cfg.topology().groups();
    auto layers = cache_cfg.topology().layers();
    for (auto& g : groups) {
        if (g.policy.group_type == rtp_llm::CacheGroupType::LINEAR) {
            g.block_num = 8;
            if (linear_tag_out) {
                *linear_tag_out = g.tag;
            }
        } else if (g.policy.group_type == rtp_llm::CacheGroupType::FULL) {
            g.block_num = static_cast<uint32_t>(p.full_blocks + 8);
            if (full_tag_out) {
                *full_tag_out = g.tag;
            }
        }
    }
    cache_cfg.setTopology(std::move(groups), std::move(layers));
    return cache_cfg;
}

rtp_llm::DeviceBlockPoolPtr findPoolByTag(const rtp_llm::CoordinatorCacheManager& mgr, const std::string& tag) {
    for (const auto& group : mgr.cacheGroups()) {
        if (group && group->tag() == tag) {
            return group->blockPool();
        }
    }
    return nullptr;
}

rtp_llm::KVCacheResourcePtr allocateHybridSequence(const std::shared_ptr<rtp_llm::CoordinatorCacheManager>& coord,
                                                   const rtp_llm::CacheConfig&                              cache_cfg,
                                                   const std::string&                                       full_tag,
                                                   const std::string&                                       linear_tag,
                                                   const rtp_llm::CacheKeysType&                            keys) {
    auto full_pool   = findPoolByTag(*coord, full_tag);
    auto linear_pool = findPoolByTag(*coord, linear_tag);
    if (!full_pool || !linear_pool) {
        return nullptr;
    }
    auto full_blocks = full_pool->malloc(keys.size());
    auto lin_blocks  = linear_pool->malloc(1);
    if (!full_blocks.has_value() || !lin_blocks.has_value()) {
        return nullptr;
    }
    full_pool->incRef(full_blocks.value());
    linear_pool->incRef(lin_blocks.value());

    rtp_llm::KVCacheResource source;
    source.initGroups(cache_cfg.topologyPtr());
    source.cacheKeys() = keys;
    source.mutableBlockIds(full_tag).assign(full_blocks.value());

    rtp_llm::BlockIndicesType linear_indices(keys.size(), rtp_llm::NULL_BLOCK_IDX);
    linear_indices.back() = lin_blocks.value().front();
    source.mutableBlockIds(linear_tag).assign(linear_indices);

    auto res = coord->incrKVCacheRef(source, keys, /*is_connector=*/true);
    full_pool->decRef(full_blocks.value());
    linear_pool->decRef(lin_blocks.value());
    return res;
}

void fillPatternHost(std::vector<uint64_t>* buf, uint64_t seed) {
    for (size_t i = 0; i < buf->size(); ++i) {
        (*buf)[i] = patternWord(seed, i);
    }
}

bool fillDeviceBufferChunked(int device, void* dev_ptr, size_t bytes, uint64_t seed, bool zero_fill) {
    if (cudaSetDevice(device) != cudaSuccess) {
        return false;
    }
    if (zero_fill) {
        return cudaMemset(dev_ptr, 0, bytes) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    constexpr size_t      kChunkBytes = 64ULL * 1024 * 1024;
    std::vector<uint64_t> host_chunk(std::min(bytes, kChunkBytes) / sizeof(uint64_t));
    size_t                offset = 0;
    size_t                word_offset = 0;
    while (offset < bytes) {
        const size_t todo      = std::min(kChunkBytes, bytes - offset);
        const size_t words     = todo / sizeof(uint64_t);
        const size_t tail_bytes = todo % sizeof(uint64_t);
        for (size_t w = 0; w < words; ++w) {
            host_chunk[w] = patternWord(seed, word_offset + w);
        }
        if (words > 0
            && cudaMemcpy(static_cast<char*>(dev_ptr) + offset,
                          host_chunk.data(),
                          words * sizeof(uint64_t),
                          cudaMemcpyHostToDevice)
                   != cudaSuccess) {
            return false;
        }
        if (tail_bytes > 0) {
            const uint64_t w = patternWord(seed, word_offset + words);
            if (cudaMemcpy(static_cast<char*>(dev_ptr) + offset + words * sizeof(uint64_t),
                           &w,
                           tail_bytes,
                           cudaMemcpyHostToDevice)
                != cudaSuccess) {
                return false;
            }
        }
        offset += todo;
        word_offset += words;
    }
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool verifyDeviceBufferPattern(int device, const void* dev_ptr, size_t bytes, uint64_t seed, std::string* err) {
    if (cudaSetDevice(device) != cudaSuccess) {
        if (err) {
            *err = "cudaSetDevice failed";
        }
        return false;
    }
    constexpr size_t      kChunkBytes = 64ULL * 1024 * 1024;
    std::vector<uint64_t> host_chunk(std::min(bytes, kChunkBytes) / sizeof(uint64_t));
    size_t                offset      = 0;
    size_t                word_offset = 0;
    while (offset < bytes) {
        const size_t todo       = std::min(kChunkBytes, bytes - offset);
        const size_t words      = todo / sizeof(uint64_t);
        const size_t tail_bytes = todo % sizeof(uint64_t);
        if (words > 0) {
            if (cudaMemcpy(host_chunk.data(),
                           static_cast<const char*>(dev_ptr) + offset,
                           words * sizeof(uint64_t),
                           cudaMemcpyDeviceToHost)
                != cudaSuccess) {
                if (err) {
                    *err = "cudaMemcpy D2H failed";
                }
                return false;
            }
            for (size_t w = 0; w < words; ++w) {
                const uint64_t exp = patternWord(seed, word_offset + w);
                if (host_chunk[w] != exp) {
                    if (err) {
                        std::ostringstream oss;
                        oss << "mismatch at byte_offset=" << (offset + w * sizeof(uint64_t)) << " got=0x" << std::hex
                            << host_chunk[w] << " exp=0x" << exp;
                        *err = oss.str();
                    }
                    return false;
                }
            }
        }
        if (tail_bytes > 0) {
            uint64_t got = 0;
            const uint64_t exp = patternWord(seed, word_offset + words);
            if (cudaMemcpy(&got,
                           static_cast<const char*>(dev_ptr) + offset + words * sizeof(uint64_t),
                           tail_bytes,
                           cudaMemcpyDeviceToHost)
                != cudaSuccess) {
                if (err) {
                    *err = "cudaMemcpy tail D2H failed";
                }
                return false;
            }
            if (std::memcmp(&got, &exp, tail_bytes) != 0) {
                if (err) {
                    *err = "tail byte mismatch at byte_offset=" + std::to_string(offset + words * sizeof(uint64_t));
                }
                return false;
            }
        }
        offset += todo;
        word_offset += words;
    }
    return true;
}

bool populateHybridResourceDeterministic(int                                                   device,
                                         const std::shared_ptr<rtp_llm::CoordinatorCacheManager>& coord,
                                         const rtp_llm::CacheTopology&                         topology,
                                         const rtp_llm::KVCacheResource&                       res,
                                         uint64_t                                              seed,
                                         bool                                                  zero_fill) {
    if (cudaSetDevice(device) != cudaSuccess) {
        return false;
    }
    std::vector<uint64_t> host_scratch;
    for (const auto& group : topology.groups()) {
        const auto& block_ids = res.blocks(group.tag);
        for (int layer_id : topology.layerIdsForGroup(group.tag)) {
            for (size_t pos = 0; pos < block_ids.size(); ++pos) {
                if (rtp_llm::isNullBlockIdx(block_ids[pos])) {
                    continue;
                }
                const auto parts = coord->convertIndexToBuffer(layer_id, group.tag, block_ids[pos]);
                for (size_t p = 0; p < parts.size(); ++p) {
                    const auto& bi = parts[p];
                    if (zero_fill) {
                        if (cudaMemsetAsync(bi.addr, 0, bi.size_bytes, nullptr) != cudaSuccess) {
                            return false;
                        }
                        continue;
                    }
                    const uint64_t block_seed = seed ^ (static_cast<uint64_t>(layer_id + 1) << 32)
                                                ^ (static_cast<uint64_t>(pos + 1) << 8) ^ static_cast<uint64_t>(p);
                    const size_t words = bi.size_bytes / sizeof(uint64_t);
                    host_scratch.resize(words);
                    fillPatternHost(&host_scratch, block_seed);
                    if (words > 0
                        && cudaMemcpyAsync(bi.addr,
                                           host_scratch.data(),
                                           words * sizeof(uint64_t),
                                           cudaMemcpyHostToDevice,
                                           nullptr)
                               != cudaSuccess) {
                        return false;
                    }
                    const size_t tail = bi.size_bytes % sizeof(uint64_t);
                    if (tail > 0) {
                        const uint64_t w = patternWord(block_seed, words);
                        if (cudaMemcpy(static_cast<char*>(bi.addr) + words * sizeof(uint64_t),
                                       &w,
                                       tail,
                                       cudaMemcpyHostToDevice)
                            != cudaSuccess) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool verifyHybridResourceDeterministic(int                                                   device,
                                       const std::shared_ptr<rtp_llm::CoordinatorCacheManager>& coord,
                                       const rtp_llm::CacheTopology&                         topology,
                                       const rtp_llm::KVCacheResource&                       res,
                                       uint64_t                                              seed,
                                       size_t*                                               verified_full_bytes_out,
                                       size_t*                                               verified_linear_bytes_out,
                                       std::string*                                          err) {
    if (cudaSetDevice(device) != cudaSuccess) {
        if (err) {
            *err = "cudaSetDevice failed";
        }
        return false;
    }
    size_t                full_bytes   = 0;
    size_t                linear_bytes = 0;
    std::vector<uint64_t> host_scratch;
    for (const auto& group : topology.groups()) {
        const auto& block_ids = res.blocks(group.tag);
        const bool  is_linear = group.policy.group_type == rtp_llm::CacheGroupType::LINEAR;
        for (int layer_id : topology.layerIdsForGroup(group.tag)) {
            for (size_t pos = 0; pos < block_ids.size(); ++pos) {
                if (rtp_llm::isNullBlockIdx(block_ids[pos])) {
                    continue;
                }
                const auto parts = coord->convertIndexToBuffer(layer_id, group.tag, block_ids[pos]);
                for (size_t p = 0; p < parts.size(); ++p) {
                    const auto&    bi         = parts[p];
                    const uint64_t block_seed = seed ^ (static_cast<uint64_t>(layer_id + 1) << 32)
                                                ^ (static_cast<uint64_t>(pos + 1) << 8) ^ static_cast<uint64_t>(p);
                    const size_t words = bi.size_bytes / sizeof(uint64_t);
                    host_scratch.resize(words);
                    if (words > 0
                        && cudaMemcpy(
                               host_scratch.data(), bi.addr, words * sizeof(uint64_t), cudaMemcpyDeviceToHost)
                               != cudaSuccess) {
                        if (err) {
                            *err = "cudaMemcpy D2H failed";
                        }
                        return false;
                    }
                    for (size_t w = 0; w < words; ++w) {
                        const uint64_t exp = patternWord(block_seed, w);
                        if (host_scratch[w] != exp) {
                            if (err) {
                                std::ostringstream oss;
                                oss << "group=" << group.tag << " layer=" << layer_id << " pos=" << pos
                                    << " word=" << w << " mismatch";
                                *err = oss.str();
                            }
                            return false;
                        }
                    }
                    const size_t tail = bi.size_bytes % sizeof(uint64_t);
                    if (tail > 0) {
                        uint64_t       got = 0;
                        const uint64_t exp = patternWord(block_seed, words);
                        if (cudaMemcpy(&got,
                                       static_cast<char*>(bi.addr) + words * sizeof(uint64_t),
                                       tail,
                                       cudaMemcpyDeviceToHost)
                            != cudaSuccess) {
                            if (err) {
                                *err = "tail cudaMemcpy D2H failed";
                            }
                            return false;
                        }
                        if (std::memcmp(&got, &exp, tail) != 0) {
                            if (err) {
                                *err = "tail mismatch in " + group.tag;
                            }
                            return false;
                        }
                    }
                    if (is_linear) {
                        linear_bytes += bi.size_bytes;
                    } else {
                        full_bytes += bi.size_bytes;
                    }
                }
            }
        }
    }
    if (verified_full_bytes_out) {
        *verified_full_bytes_out = full_bytes;
    }
    if (verified_linear_bytes_out) {
        *verified_linear_bytes_out = linear_bytes;
    }
    return true;
}

int runWorkerProcess(const BenchmarkParams& p,
                     const std::string&     side,
                     int                    ctl_rd_fd,
                     int                    ctl_wr_fd) {
    rtp_llm::initLogger();
    rtp_llm::initKmonitorFactory();

    const int my_dev   = (side == "A") ? p.dev_a : p.dev_b;
    const int peer_dev = (side == "A") ? p.dev_b : p.dev_a;
    if (cudaSetDevice(my_dev) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) {
        std::cerr << "[worker " << side << "] cudaSetDevice(" << my_dev << ") failed\n";
        return 3;
    }

    char pci_bus_id[64] = {};
    (void)cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), my_dev);
    int can_access_peer = 0;
    (void)cudaDeviceCanAccessPeer(&can_access_peer, my_dev, peer_dev);

    std::string full_tag;
    std::string linear_tag;
    auto        cache_cfg = buildQwen38LikeHybridCacheConfig(p, &full_tag, &linear_tag);
    const auto  topology  = cache_cfg.topologyPtr();

    const int my_rpc_port    = (side == "A") ? p.base_port : (p.base_port + 10);
    const int my_cache_port  = (side == "A") ? (p.base_port + 2) : (p.base_port + 12);
    const int my_direct_port = (side == "A") ? (p.base_port + 20) : (p.base_port + 22);

    auto coord = std::make_shared<rtp_llm::CoordinatorCacheManager>(cache_cfg, rtp_llm::AllocationType::DEVICE);
    coord->setUseDeviceMallocBlockPool(true);
    if (!coord->init()) {
        std::cerr << "[worker " << side << "] CoordinatorCacheManager init failed\n";
        return 4;
    }
    auto converter = std::make_shared<rtp_llm::LayerBlockConverterImpl>(coord);

    BenchmarkRpcServer rpc_server;
    if (!rpc_server.start(my_rpc_port)) {
        std::cerr << "[worker " << side << "] BenchmarkRpcServer start failed on port " << my_rpc_port << "\n";
        return 5;
    }

    rtp_llm::RuntimeConfig rt_cfg;
    rt_cfg.worker_grpc_addrs = {"127.0.0.1:" + std::to_string(my_rpc_port)};
    rt_cfg.worker_addrs      = {"127.0.0.1:" + std::to_string(my_cache_port + 1) + ":" + std::to_string(my_rpc_port)};

    rtp_llm::CacheStoreConfig cs_cfg;
    cs_cfg.cache_store_rdma_mode        = false;
    cs_cfg.cache_store_cuda_ipc_mode    = true;
    cs_cfg.messager_io_thread_count     = 2;
    cs_cfg.messager_worker_thread_count = 4;

    rtp_llm::ParallelismConfig par_cfg;
    par_cfg.tp_size = 1;
    par_cfg.tp_rank = 0;

    rtp_llm::PDSepConfig pd_cfg;
    pd_cfg.role_type                 = rtp_llm::RoleType::PDFUSION;
    pd_cfg.cache_store_listen_port   = my_cache_port;
    pd_cfg.cache_store_rdma_mode     = false;
    pd_cfg.cache_store_cuda_ipc_mode = true;

    auto p2p_cfg = rtp_llm::P2PConnectorConfig::create(
        rt_cfg, cs_cfg, par_cfg, pd_cfg, static_cast<int>(topology->layers().size()), /*llm_kv_block_size_bytes=*/0);
    p2p_cfg.scheduler_config.topology                   = topology;
    p2p_cfg.worker_config.topology                      = topology;
    p2p_cfg.scheduler_config.cache_key_tokens_per_block = p.tokens_per_block;
    p2p_cfg.worker_config.cache_key_tokens_per_block    = p.tokens_per_block;
    p2p_cfg.scheduler_config.load_cache_timeout_ms      = 60000;
    p2p_cfg.worker_config.load_cache_timeout_ms         = 60000;

    auto connector = std::make_unique<rtp_llm::P2PConnector>(p2p_cfg, converter, nullptr);
    if (!connector->init() || !connector->isBidirectional()) {
        std::cerr << "[worker " << side << "] P2PConnector PDFUSION init failed\n";
        return 6;
    }
    rpc_server.service()->setConnector(connector.get());

    rtp_llm::CacheKeysType base_keys(p.full_blocks);
    for (size_t i = 0; i < p.full_blocks; ++i) {
        base_keys[i] = static_cast<int64_t>(1000000 + i);
    }
    auto seq_res = allocateHybridSequence(coord, cache_cfg, full_tag, linear_tag, base_keys);
    if (!seq_res) {
        std::cerr << "[worker " << side << "] allocateHybridSequence failed\n";
        return 7;
    }

    // Compute exact migrated byte footprint across Full KV + Linear tail block.
    size_t full_bytes   = 0;
    size_t linear_bytes = 0;
    for (const auto& g : topology->groups()) {
        const auto& b_ids    = seq_res->blocks(g.tag);
        size_t      active_b = 0;
        for (auto bid : b_ids) {
            if (!rtp_llm::isNullBlockIdx(bid)) {
                ++active_b;
            }
        }
        const size_t group_bytes =
            topology->layerIdsForGroup(g.tag).size() * active_b * g.kvBlockStrideBytes();
        if (g.policy.group_type == rtp_llm::CacheGroupType::LINEAR) {
            linear_bytes += group_bytes;
        } else {
            full_bytes += group_bytes;
        }
    }

    {
        std::ostringstream oss;
        oss << "READY " << side << " " << pci_bus_id << " " << can_access_peer << " " << full_bytes << " "
            << linear_bytes << " " << connector->streamStore()->getLocalIpcPoolHandles().size() << "\n";
        if (!writeAll(ctl_wr_fd, oss.str())) {
            return 8;
        }
    }

    // Direct Phase 2 state (initialized after Phase 1 teardown so GPU footprint stays low).
    rtp_llm::transfer::TransferBackendPair direct_pair;
    void*                                         direct_kv_dev  = nullptr;
    void*                                         direct_lin_dev = nullptr;
    rtp_llm::transfer::KeyBlockInfoMap            direct_block_map;
    rtp_llm::transfer::IKVCacheRecvTaskPtr        direct_recv_task;

    int64_t next_req_id = (side == "A") ? 1000 : 2000;
    std::string line;
    while (readLineFd(ctl_rd_fd, &line)) {
        if (line == "EXIT") {
            break;
        }
        std::istringstream iss(line);
        std::string        cmd;
        iss >> cmd;
        if (cmd == "PUBLISH") {
            std::string key;
            uint64_t    seed = 0;
            iss >> key >> seed;
            if (!populateHybridResourceDeterministic(my_dev, coord, *topology, *seq_res, seed, /*zero_fill=*/false)) {
                writeAll(ctl_wr_fd, "ERR populate\n");
                continue;
            }
            const int64_t req_id      = next_req_id++;
            const int64_t deadline_ms = rtp_llm::currentTimeMs() + 60000;
            auto          meta        = std::make_shared<rtp_llm::MockMeta>();
            meta->setRequestId(req_id);
            meta->setUniqueKey(key);
            meta->setDeadlineMs(deadline_ms);
            auto ctx = connector->publishCachedResource(seq_res, meta);
            if (!ctx || !ctx->success()) {
                writeAll(ctl_wr_fd,
                         "ERR publish " + (ctx ? ctx->errorInfo().ToString() : std::string("null")) + "\n");
                continue;
            }
            writeAll(ctl_wr_fd, "PUBLISHED " + std::to_string(req_id) + "\n");
        } else if (cmd == "PULL") {
            std::string key;
            std::string peer_ip;
            uint32_t    peer_rpc_port = 0;
            uint64_t    seed          = 0;
            iss >> key >> peer_ip >> peer_rpc_port >> seed;
            if (!populateHybridResourceDeterministic(my_dev, coord, *topology, *seq_res, 0, /*zero_fill=*/true)) {
                writeAll(ctl_wr_fd, "ERR zero\n");
                continue;
            }
            const int64_t req_id      = next_req_id++;
            const int64_t deadline_ms = rtp_llm::currentTimeMs() + 60000;
            auto          meta        = std::make_shared<rtp_llm::MockMeta>();
            meta->setRequestId(req_id);
            meta->setUniqueKey(key);
            meta->setDeadlineMs(deadline_ms);
            meta->setPrefillAddr(peer_ip, peer_rpc_port);
            meta->setPrefillTpSize(1);
            meta->setPrefillCpSize(1);
            meta->setDecodeNeedsCompute(true);
            meta->setRequireFirstToken(false);

            rtp_llm::P2PConnector::PullCachedBlocksRequest req;
            req.request_id           = req_id;
            req.unique_key           = key;
            req.peer_ip              = peer_ip;
            req.peer_rpc_port        = peer_rpc_port;
            req.peer_tp_size         = 1;
            req.peer_cp_size         = 1;
            req.peer_role            = rtp_llm::RoleType::PDFUSION;
            req.deadline_ms          = deadline_ms;
            req.start_block_index    = 0;
            req.block_num            = -1;
            req.require_first_token  = false;
            req.decode_needs_compute = true;
            req.resource             = seq_res;
            req.meta                 = meta;

            const int64_t t0  = rtp_llm::currentTimeUs();
            auto          ctx = connector->pullCachedBlocks(req);
            if (!ctx) {
                writeAll(ctl_wr_fd, "ERR pull_null\n");
                continue;
            }
            ctx->waitDone();
            const int64_t elapsed_us = rtp_llm::currentTimeUs() - t0;
            if (!ctx->success()) {
                writeAll(ctl_wr_fd, "ERR " + ctx->errorInfo().ToString() + "\n");
                continue;
            }
            size_t      v_full = 0;
            size_t      v_lin  = 0;
            std::string v_err;
            const bool  exact = verifyHybridResourceDeterministic(
                my_dev, coord, *topology, *seq_res, seed, &v_full, &v_lin, &v_err);
            const size_t peer_handles = connector->streamStore()->getLocalIpcPoolHandles().size();
            std::ostringstream oss;
            oss << "PULLED " << elapsed_us << " " << (exact ? 1 : 0) << " " << v_full << " " << v_lin << " "
                << peer_handles << (exact ? "" : (" " + v_err)) << "\n";
            writeAll(ctl_wr_fd, oss.str());
        } else if (cmd == "PHASE1_TEARDOWN") {
            seq_res.reset();
            rpc_server.shutdown();
            connector.reset();
            converter.reset();
            coord.reset();
            (void)cudaSetDevice(my_dev);
            (void)cudaDeviceSynchronize();
            writeAll(ctl_wr_fd, "PHASE1_DONE\n");
        } else if (cmd == "DIRECT_INIT") {
            if (cudaSetDevice(my_dev) != cudaSuccess) {
                writeAll(ctl_wr_fd, "ERR cudaSetDevice\n");
                continue;
            }
            const size_t kv_pool_bytes = p.direct_kv_blocks * p.direct_kv_block_bytes;
            if (cudaMalloc(&direct_kv_dev, kv_pool_bytes) != cudaSuccess
                || cudaMalloc(&direct_lin_dev, p.direct_linear_bytes) != cudaSuccess) {
                writeAll(ctl_wr_fd, "ERR cudaMalloc_direct\n");
                continue;
            }
            rtp_llm::transfer::TransferBackendConfig cfg;
            cfg.cache_store_cuda_ipc_mode    = true;
            cfg.cache_store_listen_port      = static_cast<uint32_t>(my_direct_port);
            cfg.messager_io_thread_count     = 2;
            cfg.messager_worker_thread_count = 4;
            direct_pair = rtp_llm::transfer::createTransferBackend(
                rtp_llm::transfer::TransferBackend::kCudaIpc,
                cfg,
                side == "A" ? rtp_llm::transfer::TransferBackendRole::kSender :
                              rtp_llm::transfer::TransferBackendRole::kReceiver);
            if ((side == "A" && !direct_pair.sender) || (side == "B" && !direct_pair.receiver)) {
                writeAll(ctl_wr_fd, "ERR direct_backend\n");
                continue;
            }
            rtp_llm::BlockInfo kv_reg{true, my_dev, 0, direct_kv_dev, kv_pool_bytes};
            rtp_llm::BlockInfo lin_reg{true, my_dev, 0, direct_lin_dev, p.direct_linear_bytes};
            if (side == "A") {
                if (!direct_pair.sender->regMem(kv_reg, p.direct_kv_block_bytes)
                    || !direct_pair.sender->regMem(lin_reg, p.direct_linear_bytes)) {
                    writeAll(ctl_wr_fd, "ERR regMem_sender\n");
                    continue;
                }
            } else {
                if (!direct_pair.receiver->regMem(kv_reg, p.direct_kv_block_bytes)
                    || !direct_pair.receiver->regMem(lin_reg, p.direct_linear_bytes)) {
                    writeAll(ctl_wr_fd, "ERR regMem_recv\n");
                    continue;
                }
            }
            direct_block_map.clear();
            direct_block_map.reserve(p.direct_kv_blocks + 1);
            for (size_t b = 0; b < p.direct_kv_blocks; ++b) {
                auto kbi       = std::make_shared<rtp_llm::transfer::KeyBlockInfo>();
                kbi->cache_key = static_cast<int64_t>(b);
                void* blk_ptr = static_cast<char*>(direct_kv_dev) + b * p.direct_kv_block_bytes;
                kbi->blocks.push_back(rtp_llm::BlockInfo{true, my_dev, 0, blk_ptr, p.direct_kv_block_bytes});
                direct_block_map.emplace(static_cast<int64_t>(b), std::move(kbi));
            }
            {
                auto kbi       = std::make_shared<rtp_llm::transfer::KeyBlockInfo>();
                kbi->cache_key = static_cast<int64_t>(p.direct_kv_blocks);
                kbi->blocks.push_back(rtp_llm::BlockInfo{true, my_dev, 0, direct_lin_dev, p.direct_linear_bytes});
                direct_block_map.emplace(static_cast<int64_t>(p.direct_kv_blocks), std::move(kbi));
            }
            writeAll(ctl_wr_fd, "DIRECT_READY\n");
        } else if (cmd == "DIRECT_FILL") {
            uint64_t seed = 0;
            iss >> seed;
            const size_t kv_pool_bytes = p.direct_kv_blocks * p.direct_kv_block_bytes;
            if (!fillDeviceBufferChunked(my_dev, direct_kv_dev, kv_pool_bytes, seed, /*zero_fill=*/false)
                || !fillDeviceBufferChunked(
                    my_dev, direct_lin_dev, p.direct_linear_bytes, seed ^ 0xA5A5A5A5ULL, /*zero_fill=*/false)) {
                writeAll(ctl_wr_fd, "ERR direct_fill\n");
                continue;
            }
            writeAll(ctl_wr_fd, "DIRECT_FILLED\n");
        } else if (cmd == "DIRECT_RECV") {
            std::string key;
            iss >> key;
            const size_t kv_pool_bytes = p.direct_kv_blocks * p.direct_kv_block_bytes;
            if (!fillDeviceBufferChunked(my_dev, direct_kv_dev, kv_pool_bytes, 0, /*zero_fill=*/true)
                || !fillDeviceBufferChunked(my_dev, direct_lin_dev, p.direct_linear_bytes, 0, /*zero_fill=*/true)) {
                writeAll(ctl_wr_fd, "ERR direct_zero\n");
                continue;
            }
            rtp_llm::transfer::RecvRequest rreq{key, direct_block_map, rtp_llm::currentTimeMs() + 60000, {}};
            direct_recv_task = direct_pair.receiver->recv(rreq);
            if (!direct_recv_task) {
                writeAll(ctl_wr_fd, "ERR direct_recv_null\n");
                continue;
            }
            writeAll(ctl_wr_fd, "DIRECT_ARMED\n");
        } else if (cmd == "DIRECT_SEND") {
            std::string key;
            std::string peer_ip;
            uint32_t    peer_port = 0;
            iss >> key >> peer_ip >> peer_port;
            rtp_llm::transfer::SendRequest sreq{
                peer_ip, peer_port, key, direct_block_map, rtp_llm::currentTimeMs() + 60000, 60000};
            std::promise<void>                   done_promise;
            auto                                 fut  = done_promise.get_future();
            rtp_llm::transfer::TransferErrorCode code = rtp_llm::transfer::TransferErrorCode::UNKNOWN;
            std::string                          err_msg;
            const int64_t                        t0 = rtp_llm::currentTimeUs();
            direct_pair.sender->send(sreq, [&](rtp_llm::transfer::TransferErrorCode ec, const std::string& msg) {
                code    = ec;
                err_msg = msg;
                done_promise.set_value();
            });
            fut.wait();
            const int64_t elapsed_us = rtp_llm::currentTimeUs() - t0;
            writeAll(ctl_wr_fd,
                     "DIRECT_SENT " + std::to_string(static_cast<int>(code)) + " " + std::to_string(elapsed_us) + "\n");
        } else if (cmd == "DIRECT_VERIFY") {
            uint64_t seed = 0;
            iss >> seed;
            if (!direct_recv_task || !direct_recv_task->done() || !direct_recv_task->success()) {
                writeAll(ctl_wr_fd, "ERR recv_incomplete\n");
                continue;
            }
            const size_t kv_pool_bytes = p.direct_kv_blocks * p.direct_kv_block_bytes;
            std::string  v_err;
            const bool   kv_ok  = verifyDeviceBufferPattern(my_dev, direct_kv_dev, kv_pool_bytes, seed, &v_err);
            const bool   lin_ok = kv_ok
                                && verifyDeviceBufferPattern(
                                    my_dev, direct_lin_dev, p.direct_linear_bytes, seed ^ 0xA5A5A5A5ULL, &v_err);
            auto*        ipc_recv =
                dynamic_cast<rtp_llm::transfer::cuda_ipc::CudaIpcKVCacheReceiver*>(direct_pair.receiver.get());
            const size_t mappings = ipc_recv ? ipc_recv->regionManager()->openedPeerMappingCount() : 0;
            direct_recv_task.reset();
            writeAll(ctl_wr_fd,
                     "DIRECT_VERIFIED " + std::to_string((kv_ok && lin_ok) ? 1 : 0) + " " + std::to_string(mappings)
                         + (v_err.empty() ? "" : (" " + v_err)) + "\n");
        }
    }

    direct_recv_task.reset();
    direct_pair.sender.reset();
    direct_pair.receiver.reset();
    if (direct_kv_dev || direct_lin_dev) {
        (void)cudaSetDevice(my_dev);
        if (direct_kv_dev) {
            (void)cudaFree(direct_kv_dev);
        }
        if (direct_lin_dev) {
            (void)cudaFree(direct_lin_dev);
        }
    }
    seq_res.reset();
    rpc_server.shutdown();
    connector.reset();
    converter.reset();
    coord.reset();
    writeAll(ctl_wr_fd, "BYE\n");
    rtp_llm::stopKmonitorFactory();
    return 0;
}

int spawnChild(const std::string& self_exe,
               const BenchmarkParams& p,
               const std::string& side,
               int*               wr_fd_out,
               int*               rd_fd_out,
               pid_t*             pid_out) {
    int p2c[2]{-1, -1};
    int c2p[2]{-1, -1};
    if (pipe(p2c) != 0 || pipe(c2p) != 0) {
        return -1;
    }
    const pid_t pid = fork();
    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        close(p2c[1]);
        close(c2p[0]);
        std::string rd_s    = std::to_string(p2c[0]);
        std::string wr_s    = std::to_string(c2p[1]);
        std::string da_s    = std::to_string(p.dev_a);
        std::string db_s    = std::to_string(p.dev_b);
        std::string bp_s    = std::to_string(p.base_port);
        std::string fl_s    = std::to_string(p.full_layers);
        std::string ll_s    = std::to_string(p.linear_layers);
        std::string fb_s    = std::to_string(p.full_blocks);
        std::string tp_s    = std::to_string(p.tokens_per_block);
        std::string dkb_s   = std::to_string(p.direct_kv_blocks);
        std::string dkbs_s  = std::to_string(p.direct_kv_block_bytes);
        std::string dlbs_s  = std::to_string(p.direct_linear_bytes);
        std::vector<char*> argv_exec{
            const_cast<char*>(self_exe.c_str()),
            const_cast<char*>("--role"),
            const_cast<char*>("worker"),
            const_cast<char*>("--side"),
            const_cast<char*>(side.c_str()),
            const_cast<char*>("--dev_a"),
            const_cast<char*>(da_s.c_str()),
            const_cast<char*>("--dev_b"),
            const_cast<char*>(db_s.c_str()),
            const_cast<char*>("--base_port"),
            const_cast<char*>(bp_s.c_str()),
            const_cast<char*>("--full_layers"),
            const_cast<char*>(fl_s.c_str()),
            const_cast<char*>("--linear_layers"),
            const_cast<char*>(ll_s.c_str()),
            const_cast<char*>("--full_blocks"),
            const_cast<char*>(fb_s.c_str()),
            const_cast<char*>("--tokens_per_block"),
            const_cast<char*>(tp_s.c_str()),
            const_cast<char*>("--direct_kv_blocks"),
            const_cast<char*>(dkb_s.c_str()),
            const_cast<char*>("--direct_kv_block_bytes"),
            const_cast<char*>(dkbs_s.c_str()),
            const_cast<char*>("--direct_linear_bytes"),
            const_cast<char*>(dlbs_s.c_str()),
            const_cast<char*>("--ctl_rd_fd"),
            const_cast<char*>(rd_s.c_str()),
            const_cast<char*>("--ctl_wr_fd"),
            const_cast<char*>(wr_s.c_str()),
            nullptr,
        };
        execv(self_exe.c_str(), argv_exec.data());
        _exit(127);
    }
    close(p2c[0]);
    close(c2p[1]);
    *wr_fd_out = p2c[1];
    *rd_fd_out = c2p[0];
    *pid_out   = pid;
    return 0;
}

std::string getSelfExe() {
    char          buf[4096] = {};
    const ssize_t n         = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    return n > 0 ? std::string(buf, static_cast<size_t>(n)) : "";
}
#endif

}  // namespace

int main(int argc, char** argv) {
#if !USING_CUDA
    std::cerr << "P2PNvlinkBenchmarkMain built without USING_CUDA\n";
    return 1;
#else
    BenchmarkParams p;
    std::string     role = "coordinator";
    std::string     side = "A";
    int             ctl_rd_fd = -1;
    int             ctl_wr_fd = -1;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const std::string val = argv[i + 1];
        if (key == "--role") {
            role = val;
        } else if (key == "--side") {
            side = val;
        } else if (key == "--dev_a") {
            p.dev_a = std::stoi(val);
        } else if (key == "--dev_b") {
            p.dev_b = std::stoi(val);
        } else if (key == "--base_port") {
            p.base_port = std::stoi(val);
        } else if (key == "--full_layers") {
            p.full_layers = static_cast<size_t>(std::stoull(val));
        } else if (key == "--linear_layers") {
            p.linear_layers = static_cast<size_t>(std::stoull(val));
        } else if (key == "--full_blocks") {
            p.full_blocks = static_cast<size_t>(std::stoull(val));
        } else if (key == "--tokens_per_block") {
            p.tokens_per_block = static_cast<size_t>(std::stoull(val));
        } else if (key == "--direct_kv_blocks") {
            p.direct_kv_blocks = static_cast<size_t>(std::stoull(val));
        } else if (key == "--direct_kv_block_bytes") {
            p.direct_kv_block_bytes = static_cast<size_t>(std::stoull(val));
        } else if (key == "--direct_linear_bytes") {
            p.direct_linear_bytes = static_cast<size_t>(std::stoull(val));
        } else if (key == "--warmup_rounds") {
            p.warmup_rounds = std::stoi(val);
        } else if (key == "--measure_rounds") {
            p.measure_rounds = std::stoi(val);
        } else if (key == "--ctl_rd_fd") {
            ctl_rd_fd = std::stoi(val);
        } else if (key == "--ctl_wr_fd") {
            ctl_wr_fd = std::stoi(val);
        }
    }

    if (role == "worker") {
        return runWorkerProcess(p, side, ctl_rd_fd, ctl_wr_fd);
    }

    // Coordinator intentionally avoids calling any CUDA API before spawning workers
    // so both child processes initialize clean, independent CUDA IPC contexts.
    const std::string self_exe = getSelfExe();
    if (self_exe.empty()) {
        std::cerr << "Failed to resolve /proc/self/exe\n";
        return 2;
    }

    int   a_wr = -1, a_rd = -1;
    int   b_wr = -1, b_rd = -1;
    pid_t pid_a = -1, pid_b = -1;
    if (spawnChild(self_exe, p, "A", &a_wr, &a_rd, &pid_a) != 0
        || spawnChild(self_exe, p, "B", &b_wr, &b_rd, &pid_b) != 0) {
        std::cerr << "Failed to spawn worker processes\n";
        return 3;
    }

    std::string ready_a, ready_b;
    if (!readLineFd(a_rd, &ready_a) || !readLineFd(b_rd, &ready_b)) {
        std::cerr << "Workers failed before READY\n";
        return 4;
    }
    std::string tag_a, side_a, pci_a;
    int         can_ab = 0;
    size_t      full_bytes_a = 0, lin_bytes_a = 0, pools_a = 0;
    {
        std::istringstream iss(ready_a);
        iss >> tag_a >> side_a >> pci_a >> can_ab >> full_bytes_a >> lin_bytes_a >> pools_a;
    }
    std::string tag_b, side_b, pci_b;
    int         can_ba = 0;
    size_t      full_bytes_b = 0, lin_bytes_b = 0, pools_b = 0;
    {
        std::istringstream iss(ready_b);
        iss >> tag_b >> side_b >> pci_b >> can_ba >> full_bytes_b >> lin_bytes_b >> pools_b;
    }
    std::cout << "=== 2-Process NVLink CUDA IPC Peer Info ===\n"
              << "Worker A: pid=" << pid_a << " dev=" << p.dev_a << " pci=" << pci_a
              << " canAccessPeer(A->B)=" << can_ab << " exported_pools=" << pools_a << "\n"
              << "Worker B: pid=" << pid_b << " dev=" << p.dev_b << " pci=" << pci_b
              << " canAccessPeer(B->A)=" << can_ba << " exported_pools=" << pools_b << "\n";
    if (tag_a != "READY" || tag_b != "READY" || can_ab != 1 || can_ba != 1) {
        std::cerr << "Peer P2P capability check failed: can_ab=" << can_ab << " can_ba=" << can_ba << "\n";
        writeAll(a_wr, "EXIT\n");
        writeAll(b_wr, "EXIT\n");
        waitpid(pid_a, nullptr, 0);
        waitpid(pid_b, nullptr, 0);
        return 5;
    }

    const size_t total_phase1_bytes = full_bytes_a + lin_bytes_a;
    std::cout << "\n=== Phase 1: E2E P2PConnector (PDFUSION + kCudaIpc) Hybrid KV+Linear ===\n"
              << "Full KV bytes: " << full_bytes_a << " (" << p.full_blocks << " seq blocks x " << p.full_layers
              << " layers)\n"
              << "Linear tail bytes: " << lin_bytes_a << " (1 tail block x " << p.linear_layers << " layers)\n"
              << "Total migrated payload: " << total_phase1_bytes << " bytes ("
              << std::fixed << std::setprecision(3) << (static_cast<double>(total_phase1_bytes) / 1e9) << " GB)\n";

    std::vector<double> phase1_ms;
    for (int r = 0; r < p.warmup_rounds + p.measure_rounds; ++r) {
        const std::string key  = "p2p_nvlink_r" + std::to_string(r);
        const uint64_t    seed = 0x51500000ULL + static_cast<uint64_t>(r) * 0x10001ULL;
        writeAll(a_wr, "PUBLISH " + key + " " + std::to_string(seed) + "\n");
        std::string pub_resp;
        if (!readLineFd(a_rd, &pub_resp) || pub_resp.rfind("PUBLISHED", 0) != 0) {
            std::cerr << "PUBLISH failed: " << pub_resp << "\n";
            return 6;
        }
        writeAll(b_wr,
                 "PULL " + key + " 127.0.0.1 " + std::to_string(p.base_port) + " " + std::to_string(seed) + "\n");
        std::string pull_resp;
        if (!readLineFd(b_rd, &pull_resp) || pull_resp.rfind("PULLED", 0) != 0) {
            std::cerr << "PULL failed: " << pull_resp << "\n";
            return 7;
        }
        std::string        ptag;
        int64_t            us = 0;
        int                exact = 0;
        size_t             vf = 0, vl = 0, ph = 0;
        std::istringstream iss(pull_resp);
        iss >> ptag >> us >> exact >> vf >> vl >> ph;
        const double ms   = static_cast<double>(us) / 1000.0;
        const double gbps = (static_cast<double>(total_phase1_bytes) / 1e9) / (static_cast<double>(us) / 1e6);
        std::cout << (r < p.warmup_rounds ? "  [warmup] " : "  [meas]   ") << key << ": latency=" << ms
                  << " ms, bw=" << gbps << " GB/s, byte_exact=" << exact << ", full_verified=" << vf
                  << ", linear_verified=" << vl << ", peer_ipc_handles=" << ph << "\n";
        if (exact != 1 || vf != full_bytes_a || vl != lin_bytes_a) {
            std::cerr << "Byte verification failed in Phase 1: " << pull_resp << "\n";
            return 8;
        }
        if (r >= p.warmup_rounds) {
            phase1_ms.push_back(ms);
        }
    }

    writeAll(a_wr, "PHASE1_TEARDOWN\n");
    writeAll(b_wr, "PHASE1_TEARDOWN\n");
    std::string td_a, td_b;
    readLineFd(a_rd, &td_a);
    readLineFd(b_rd, &td_b);

    // Phase 2: Direct kCudaIpc 2-Process Benchmark (100K KV blocks + 1 Linear tail block = 5.120 GB exact).
    writeAll(a_wr, "DIRECT_INIT\n");
    writeAll(b_wr, "DIRECT_INIT\n");
    std::string dr_a, dr_b;
    if (!readLineFd(a_rd, &dr_a) || dr_a != "DIRECT_READY" || !readLineFd(b_rd, &dr_b) || dr_b != "DIRECT_READY") {
        std::cerr << "DIRECT_INIT failed: A=" << dr_a << " B=" << dr_b << "\n";
        return 9;
    }

    const size_t direct_kv_bytes    = p.direct_kv_blocks * p.direct_kv_block_bytes;
    const size_t direct_total_bytes = direct_kv_bytes + p.direct_linear_bytes;
    std::cout << "\n=== Phase 2: Direct 2-Process CudaIpc (kCudaIpc) KV+Linear Transfer ===\n"
              << "Full KV blocks: " << p.direct_kv_blocks << " x " << p.direct_kv_block_bytes << " B = "
              << direct_kv_bytes << " B\n"
              << "Linear tail block: 1 x " << p.direct_linear_bytes << " B\n"
              << "Total migrated payload: " << direct_total_bytes << " bytes ("
              << (static_cast<double>(direct_total_bytes) / 1e9) << " GB)\n";

    std::vector<double> phase2_ms;
    for (int r = 0; r < p.warmup_rounds + p.measure_rounds; ++r) {
        const std::string key  = "direct_r" + std::to_string(r);
        const uint64_t    seed = 0xD1EC0000ULL + static_cast<uint64_t>(r) * 0x10001ULL;
        writeAll(a_wr, "DIRECT_FILL " + std::to_string(seed) + "\n");
        std::string df_resp;
        if (!readLineFd(a_rd, &df_resp) || df_resp != "DIRECT_FILLED") {
            std::cerr << "DIRECT_FILL failed: " << df_resp << "\n";
            return 10;
        }
        writeAll(b_wr, "DIRECT_RECV " + key + "\n");
        std::string da_resp;
        if (!readLineFd(b_rd, &da_resp) || da_resp != "DIRECT_ARMED") {
            std::cerr << "DIRECT_RECV failed: " << da_resp << "\n";
            return 11;
        }
        writeAll(a_wr, "DIRECT_SEND " + key + " 127.0.0.1 " + std::to_string(p.base_port + 22) + "\n");
        std::string ds_resp;
        if (!readLineFd(a_rd, &ds_resp) || ds_resp.rfind("DIRECT_SENT", 0) != 0) {
            std::cerr << "DIRECT_SEND failed: " << ds_resp << "\n";
            return 12;
        }
        std::string        stag;
        int                err_int = -1;
        int64_t            us      = 0;
        std::istringstream iss_s(ds_resp);
        iss_s >> stag >> err_int >> us;

        writeAll(b_wr, "DIRECT_VERIFY " + std::to_string(seed) + "\n");
        std::string dv_resp;
        if (!readLineFd(b_rd, &dv_resp) || dv_resp.rfind("DIRECT_VERIFIED", 0) != 0) {
            std::cerr << "DIRECT_VERIFY failed: " << dv_resp << "\n";
            return 13;
        }
        std::string        vtag;
        int                exact    = 0;
        size_t             mappings = 0;
        std::istringstream iss_v(dv_resp);
        iss_v >> vtag >> exact >> mappings;

        const double ms   = static_cast<double>(us) / 1000.0;
        const double gbps = (static_cast<double>(direct_total_bytes) / 1e9) / (static_cast<double>(us) / 1e6);
        std::cout << (r < p.warmup_rounds ? "  [warmup] " : "  [meas]   ") << key << ": err=" << err_int
                  << ", latency=" << ms << " ms, bw=" << gbps << " GB/s, byte_exact=" << exact
                  << ", opened_ipc_mappings=" << mappings << "\n";
        if (err_int != 0 || exact != 1) {
            std::cerr << "Direct transfer failed or byte mismatch: " << dv_resp << "\n";
            return 14;
        }
        if (r >= p.warmup_rounds) {
            phase2_ms.push_back(ms);
        }
    }

    auto print_summary = [](const char* label, size_t bytes, std::vector<double> ms_list) {
        if (ms_list.empty()) {
            return;
        }
        std::sort(ms_list.begin(), ms_list.end());
        const double min_ms = ms_list.front();
        const double med_ms = ms_list[ms_list.size() / 2];
        const double bw_max = (static_cast<double>(bytes) / 1e9) / (min_ms / 1000.0);
        const double bw_med = (static_cast<double>(bytes) / 1e9) / (med_ms / 1000.0);
        std::cout << label << ": min_latency=" << min_ms << " ms (" << bw_max << " GB/s), median_latency=" << med_ms
                  << " ms (" << bw_med << " GB/s)\n";
    };

    std::cout << "\n=== Summary ===\n";
    print_summary("Phase 1 E2E P2PConnector", total_phase1_bytes, phase1_ms);
    print_summary("Phase 2 Direct kCudaIpc ", direct_total_bytes, phase2_ms);

    writeAll(a_wr, "EXIT\n");
    writeAll(b_wr, "EXIT\n");
    std::string bye_a, bye_b;
    readLineFd(a_rd, &bye_a);
    readLineFd(b_rd, &bye_b);
    close(a_wr);
    close(a_rd);
    close(b_wr);
    close(b_rd);

    int st_a = 0, st_b = 0;
    waitpid(pid_a, &st_a, 0);
    waitpid(pid_b, &st_b, 0);
    const bool ok = WIFEXITED(st_a) && WEXITSTATUS(st_a) == 0 && WIFEXITED(st_b) && WEXITSTATUS(st_b) == 0;
    return ok ? 0 : 15;
#endif
}
