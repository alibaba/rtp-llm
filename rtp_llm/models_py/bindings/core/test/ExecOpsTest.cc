#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/LinearKVCacheSpec.h"
#include "rtp_llm/cpp/cache/test/TestLayoutSpec.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/disaggregate/cache_store/CacheStore.h"
#include "rtp_llm/cpp/testing/TestLogCapture.h"
#include "rtp_llm/cpp/utils/KVCacheUtils.h"
#include "rtp_llm/models_py/bindings/core/CacheStoreAsyncWriter.h"
#if USING_CUDA
#include <ATen/cuda/CUDAGeneratorImpl.h>
#endif
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

using namespace rtp_llm;

// MockCacheStore: captures every store() call (request-id + block count).
class MockCacheStore: public rtp_llm::CacheStore {
public:
    struct BlockRecord {
        void*    addr{nullptr};
        uint32_t len{0};
    };

    struct StoreRecord {
        std::string                                  request_id;
        size_t                                       block_count{0};
        std::unordered_map<std::string, BlockRecord> blocks;
        std::vector<std::string>                     block_keys;
    };
    std::vector<StoreRecord> records;
    bool                     store_success            = true;
    CacheStoreErrorCode      store_error              = CacheStoreErrorCode::None;
    bool                     throw_on_store           = false;
    bool                     duplicate_store_callback = false;
    bool                     load_success             = true;
    CacheStoreErrorCode      load_error               = CacheStoreErrorCode::None;

    void store(const std::shared_ptr<rtp_llm::RequestBlockBuffer>& buf,
               rtp_llm::CacheStoreStoreDoneCallback                cb) override {
        StoreRecord record;
        record.request_id  = buf->getRequestId();
        record.block_count = buf->getBlocksCount();
        for (const auto& [key, block] : buf->getBlocks()) {
            record.blocks.emplace(key, BlockRecord{block->addr.get(), block->len});
            record.block_keys.push_back(key);
        }
        records.push_back(std::move(record));
        if (throw_on_store) {
            throw std::runtime_error("synchronous store failure");
        }
        if (cb) {
            cb(store_success, store_error);
            if (duplicate_store_callback) {
                cb(store_success, store_error);
            }
        }
    }

    void load(const std::shared_ptr<rtp_llm::RequestBlockBuffer>&,
              rtp_llm::CacheStoreLoadDoneCallback callback,
              const std::string&,
              uint32_t,
              uint32_t,
              uint32_t,
              int,
              int) override {
        callback(load_success, load_error);
    }

    std::shared_ptr<rtp_llm::LoadContext> loadBuffers(const std::vector<std::shared_ptr<rtp_llm::RequestBlockBuffer>>&,
                                                      const std::string&,
                                                      uint32_t,
                                                      uint32_t,
                                                      int64_t,
                                                      rtp_llm::LoadContext::CheckCancelFunc,
                                                      int,
                                                      int) override {
        return nullptr;
    }

    std::shared_ptr<rtp_llm::StoreContext>
    storeBuffers(const std::vector<std::shared_ptr<rtp_llm::RequestBlockBuffer>>&, int64_t) override {
        return nullptr;
    }

    std::shared_ptr<rtp_llm::RemoteStoreTask>
    submitRemoteStoreTask(const std::shared_ptr<rtp_llm::RemoteStoreRequest>&,
                          const std::shared_ptr<rtp_llm::CacheStoreRemoteStoreMetricsCollector>&,
                          rtp_llm::RemoteStoreTask::CheckCancelFunc) override {
        return nullptr;
    }

    void releaseRemoteStoreTask(const std::shared_ptr<rtp_llm::RemoteStoreTask>&) override {}

    bool regUserBuffers(const std::vector<std::shared_ptr<rtp_llm::BlockBuffer>>&) override {
        return true;
    }

    std::shared_ptr<rtp_llm::BlockBuffer> findUserBuffer(const std::string&) override {
        return nullptr;
    }

    const std::shared_ptr<rtp_llm::MemoryUtil>& getMemoryUtil() const override {
        return null_util_;
    }

    void debugInfo() override {}

private:
    std::shared_ptr<rtp_llm::MemoryUtil> null_util_;
};

static size_t countKeyPrefix(const std::vector<std::string>& keys, const std::string& prefix) {
    return static_cast<size_t>(
        std::count_if(keys.begin(), keys.end(), [&](const auto& key) { return key.rfind(prefix, 0) == 0; }));
}

static torch_ext::PyCacheStoreInputs makePyCacheStoreInputs(size_t tokens_per_block, size_t block_num) {
    torch_ext::PyCacheStoreInputs inputs;
    inputs.input_lengths_host    = torch::tensor({static_cast<int32_t>(tokens_per_block * block_num)}, torch::kInt32);
    inputs.prefix_lengths_host   = torch::tensor({0}, torch::kInt32);
    inputs.publish_start_tokens  = torch::tensor({0}, torch::kInt32);
    inputs.host_kv_cache_offset  = torch::arange(static_cast<int64_t>(block_num), torch::kInt32).reshape({1, -1});
    inputs.request_id            = torch::tensor({int64_t(42)}, torch::kInt64);
    inputs.request_pd_separation = torch::tensor({true}, torch::kBool);
    inputs.cache_keys = torch::arange(int64_t(100), int64_t(100 + block_num), torch::kInt64).reshape({1, -1});
    return inputs;
}

static torch::Tensor makeNonContiguousVector(const torch::Tensor& values, int64_t gap_value) {
    auto storage = torch::empty({values.numel(), 2}, values.options());
    storage.select(1, 0).copy_(values);
    storage.select(1, 1).fill_(gap_value);
    return storage.select(1, 0);
}

static torch::Tensor makeNonContiguousMatrix(const torch::Tensor& values, int64_t gap_value) {
    auto storage = torch::full({values.size(0), values.size(1) * 2}, gap_value, values.options());
    auto view    = storage.slice(/*dim=*/1, /*start=*/0, /*end=*/values.size(1) * 2, /*step=*/2);
    view.copy_(values);
    return view;
}

static std::shared_ptr<KVCacheSpec> makeTestSpec(const std::string& tag, size_t tokens_per_block, bool mla_cache) {
    std::shared_ptr<KVCacheSpec> spec = mla_cache ?
                                            std::static_pointer_cast<KVCacheSpec>(std::make_shared<MLAKVCacheSpec>()) :
                                            std::static_pointer_cast<KVCacheSpec>(std::make_shared<MHAKVCacheSpec>());
    spec->tag                         = tag;
    spec->seq_size_per_block          = static_cast<uint32_t>(tokens_per_block);
    spec->kernel_seq_size_per_block   = static_cast<uint32_t>(tokens_per_block);
    return spec;
}

static CacheConfig makeCacheConfig(size_t             tokens_per_block,
                                   size_t             physical_kv_stride,
                                   size_t             physical_scale_stride,
                                   size_t             block_num,
                                   const std::string& tag               = "default",
                                   int                layer_id          = 0,
                                   CacheGroupPolicy   policy            = defaultCacheGroupPolicy(CacheGroupType::FULL),
                                   bool               add_dummy_group   = false,
                                   bool               mla_cache         = false,
                                   size_t             transfer_kv_bytes = 0,
                                   size_t             transfer_scale_bytes = 0,
                                   bool               opaque_store         = false) {
    CacheConfig config;
    config.seq_size_per_block                    = tokens_per_block;

    GroupBase target_group;
    target_group.tag       = tag;
    target_group.spec      = makeTestSpec(tag, tokens_per_block, mla_cache);
    target_group.policy    = policy;
    target_group.block_num = static_cast<uint32_t>(block_num);
    test::setGroupLayout(target_group,
                         transfer_kv_bytes == 0 ? physical_kv_stride : transfer_kv_bytes,
                         transfer_scale_bytes == 0 ? physical_scale_stride : transfer_scale_bytes);

    std::vector<LayerBase> layers(static_cast<size_t>(layer_id + 1));
    for (size_t i = 0; i < layers.size(); ++i) {
        layers[i].layer_id = static_cast<int>(i);
    }

    std::vector<GroupBase> groups;
    if (add_dummy_group) {
        GroupBase dummy_group;
        dummy_group.tag       = tag == "full" ? "linear" : "full";
        dummy_group.spec      = makeTestSpec(dummy_group.tag, tokens_per_block, false);
        dummy_group.policy    = defaultCacheGroupPolicy(CacheGroupType::FULL);
        dummy_group.block_num = static_cast<uint32_t>(block_num);
        test::setGroupLayout(dummy_group, physical_kv_stride, physical_scale_stride);
        for (int i = 0; i < layer_id; ++i) {
            layers[static_cast<size_t>(i)].group_tags = {dummy_group.tag};
        }
        groups.push_back(std::move(dummy_group));
    } else {
        for (int i = 0; i < layer_id; ++i) {
            layers[static_cast<size_t>(i)].group_tags = {tag};
        }
    }
    layers[static_cast<size_t>(layer_id)].group_tags = {tag};
    groups.push_back(std::move(target_group));
    config.setTopology(0, std::move(groups), std::move(layers));
    ::rtp_llm::test::setTestModuleAttributes(config, DataType::TYPE_INVALID, false, false, false, opaque_store);
    return config;
}

static std::string cacheKeyAt(const torch_ext::PyCacheStoreInputs& inputs,
                              size_t                               index,
                              int                                  layer_id,
                              const std::string&                   tag      = "default",
                              size_t                               model_id = 0) {
    return makeCacheKey(model_id, std::to_string(inputs.cache_keys.data_ptr<int64_t>()[index]), layer_id, tag);
}

static void expectMlaPhysicalViewUsesExplicitStride(const torch::Tensor& kv_cache_base, size_t blocks_to_write = 4) {
    constexpr size_t physical_block_num        = 4;
    constexpr size_t physical_tokens_per_block = 8;
    constexpr int    kernel_tokens_per_block   = 2;

    ASSERT_EQ(static_cast<size_t>(kv_cache_base.size(0)), physical_block_num);
    const size_t explicit_stride = static_cast<size_t>(kv_cache_base.nbytes()) / physical_block_num;
    auto         cache_store     = std::make_shared<MockCacheStore>();
    auto         inputs          = makePyCacheStoreInputs(physical_tokens_per_block, physical_block_num);
    inputs.input_lengths_host.fill_(static_cast<int64_t>(physical_tokens_per_block * blocks_to_write));
    auto config = makeCacheConfig(physical_tokens_per_block,
                                  explicit_stride,
                                  /*physical_scale_stride=*/0,
                                  physical_block_num,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = kv_cache_base;
    layer_cache.seq_size_per_block = kernel_tokens_per_block;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    const auto& record = cache_store->records.front();
    ASSERT_EQ(record.block_count, blocks_to_write);
    ASSERT_EQ(record.blocks.size(), blocks_to_write);

    const auto base_addr   = reinterpret_cast<uintptr_t>(kv_cache_base.data_ptr());
    const auto storage_end = base_addr + static_cast<size_t>(kv_cache_base.nbytes());
    for (size_t block_id = 0; block_id < blocks_to_write; ++block_id) {
        const std::string key = "kv_" + cacheKeyAt(inputs, block_id, 0);
        const auto        it  = record.blocks.find(key);
        ASSERT_NE(it, record.blocks.end()) << "missing block " << key;
        const auto addr = reinterpret_cast<uintptr_t>(it->second.addr);
        EXPECT_EQ(addr, base_addr + block_id * explicit_stride);
        EXPECT_EQ(it->second.len, explicit_stride);
        EXPECT_LE(addr + it->second.len, storage_end);
    }
}

class ExecOpsTest: public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        initRuntime(/*device_id=*/0);
    }
};

TEST_F(ExecOpsTest, testInitRuntimeIdempotent) {
    // Second call should be a no-op (already initialized).
    initRuntime(0);
    ASSERT_TRUE(isRuntimeInitialized());
}

TEST_F(ExecOpsTest, testRuntimeSyncAndCheck) {
    ASSERT_NO_THROW(runtimeSyncAndCheck());
}

TEST_F(ExecOpsTest, testRuntimeCreateEvent) {
    auto event = runtimeCreateEvent();
    ASSERT_NE(event, nullptr);
    ASSERT_NO_THROW(event->synchronize());
}

TEST_F(ExecOpsTest, testOptionalEventOnlyDropsPreRecordBadAlloc) {
    auto fail_allocation = []() -> std::shared_ptr<torch::Event> { throw std::bad_alloc(); };
    EXPECT_EQ(rtp_llm::detail::tryCreateRecordedEvent(fail_allocation, [](torch::Event&) { ADD_FAILURE(); }), nullptr);

    auto event = runtimeTryCreateEvent();
    ASSERT_NE(event, nullptr);
    ASSERT_TRUE(event->was_marked_for_recording());
    EXPECT_THROW(rtp_llm::detail::tryCreateRecordedEvent([&] { return event; }, [](torch::Event&) { throw std::bad_alloc(); }),
                 std::bad_alloc);
}

TEST_F(ExecOpsTest, testCopyD2D) {
    auto       src = torch::randn({16}, torch::kCUDA);
    auto       dst = torch::empty({16}, torch::kCUDA);
    CopyParams params{dst, src};
    ASSERT_NO_THROW(runtimeCopy(params));
    runtimeSyncAndCheck();
    ASSERT_TRUE(torch::equal(src, dst));
}

TEST_F(ExecOpsTest, testCopyH2D) {
    auto       src = torch::randn({16}, torch::kCPU);
    auto       dst = torch::empty({16}, torch::kCUDA);
    CopyParams params{dst, src};
    ASSERT_NO_THROW(runtimeCopy(params));
    runtimeSyncAndCheck();
    ASSERT_TRUE(torch::equal(src, dst.cpu()));
}

TEST_F(ExecOpsTest, testCopyD2H) {
    auto       src = torch::randn({16}, torch::kCUDA);
    auto       dst = torch::empty({16}, torch::kCPU);
    CopyParams params{dst, src};
    ASSERT_NO_THROW(runtimeCopy(params));
    ASSERT_TRUE(torch::equal(src.cpu(), dst));
}

TEST_F(ExecOpsTest, testNoBlockCopy) {
    auto       src = torch::randn({32}, torch::kCUDA);
    auto       dst = torch::empty({32}, torch::kCUDA);
    CopyParams params{dst, src};
    ASSERT_NO_THROW(execNoBlockCopy(params));
    runtimeSyncAndCheck();
    ASSERT_TRUE(torch::equal(src, dst));
}

TEST_F(ExecOpsTest, testGetGpuExecStatus) {
    auto status = getGpuExecStatus();
    ASSERT_GT(status.device_memory_status.free_bytes, 0u);
    ASSERT_GT(status.device_memory_status.available_bytes, 0u);
}

TEST_F(ExecOpsTest, testRuntimeMaskLogits) {
    auto logits = torch::ones({2, 8}, torch::kCUDA);
    auto mask   = torch::zeros({2, 8}, torch::TensorOptions(torch::kBool).device(torch::kCUDA));
    mask[0][0]  = true;
    mask[1][3]  = true;

    ASSERT_NO_THROW(runtimeMaskLogits(logits, mask));
    runtimeSyncAndCheck();

    auto result = logits.cpu();
    EXPECT_TRUE(std::isinf(result[0][0].item<float>()));
    EXPECT_LT(result[0][0].item<float>(), 0.0f);
    EXPECT_TRUE(std::isinf(result[1][3].item<float>()));
    EXPECT_LT(result[1][3].item<float>(), 0.0f);
    EXPECT_FLOAT_EQ(result[0][1].item<float>(), 1.0f);
    EXPECT_FLOAT_EQ(result[1][2].item<float>(), 1.0f);
}

TEST_F(ExecOpsTest, testRuntimeApplyPackedMaskLogitsUsesCompactRowMapping) {
    constexpr int64_t vocab_size        = 35;
    constexpr int64_t logits_columns    = 40;
    auto              packed_allow_mask = torch::tensor({1, 4, 2, 2}, torch::kInt32).reshape({2, 2}).to(torch::kCUDA);
    auto              row_indices       = torch::tensor({1, 3}, torch::kInt32).to(torch::kCUDA);

    for (const auto dtype : {torch::kFloat32, torch::kFloat16, torch::kBFloat16}) {
        auto logits = torch::ones({4, logits_columns}, torch::TensorOptions(dtype).device(torch::kCUDA));
        ASSERT_NO_THROW(runtimeApplyPackedMaskLogits(logits, packed_allow_mask, row_indices, vocab_size));
        runtimeSyncAndCheck();

        auto result = logits.to(torch::kFloat32).cpu().contiguous();
        for (int64_t row = 0; row < result.size(0); ++row) {
            for (int64_t token = 0; token < result.size(1); ++token) {
                const bool allowed = row == 0 || row == 2 || token >= vocab_size
                                     || (row == 1 && (token == 0 || token == 34))
                                     || (row == 3 && (token == 1 || token == 33));
                if (allowed) {
                    EXPECT_FLOAT_EQ(result[row][token].item<float>(), 1.0f);
                } else if (dtype == torch::kFloat32) {
                    EXPECT_FLOAT_EQ(result[row][token].item<float>(), -std::numeric_limits<float>::max());
                } else {
                    EXPECT_TRUE(std::isinf(result[row][token].item<float>()));
                    EXPECT_LT(result[row][token].item<float>(), 0.0f);
                }
            }
        }
    }
}

TEST_F(ExecOpsTest, testRuntimeApplyPackedMaskLogitsSupportsSingleRowIdentityMapping) {
    constexpr int64_t vocab_size = 35;
    auto              logits = torch::ones({vocab_size}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    auto              packed_allow_mask = torch::tensor({1, 4}, torch::kInt32).reshape({1, 2}).to(torch::kCUDA);

    ASSERT_NO_THROW(runtimeApplyPackedMaskLogits(logits, packed_allow_mask, vocab_size));
    runtimeSyncAndCheck();

    auto result = logits.cpu().contiguous();
    for (int64_t token = 0; token < vocab_size; ++token) {
        if (token == 0 || token == 34) {
            EXPECT_FLOAT_EQ(result[token].item<float>(), 1.0f);
        } else {
            EXPECT_FLOAT_EQ(result[token].item<float>(), -std::numeric_limits<float>::max());
        }
    }
}

TEST_F(ExecOpsTest, testRuntimeApplyPackedMaskLogitsSkipsOutOfRangeRows) {
    constexpr int64_t vocab_size = 4;
    auto              logits = torch::ones({3, vocab_size}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    auto packed_allow_mask   = torch::zeros({3, 1}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
    auto row_indices         = torch::tensor({-1, 1, 3}, torch::kInt32).to(torch::kCUDA);

    ASSERT_NO_THROW(runtimeApplyPackedMaskLogits(logits, packed_allow_mask, row_indices, vocab_size));
    runtimeSyncAndCheck();

    auto result = logits.cpu().to(torch::kFloat32).contiguous();
    for (int64_t token = 0; token < vocab_size; ++token) {
        EXPECT_FLOAT_EQ(result[0][token].item<float>(), 1.0f);
        EXPECT_FLOAT_EQ(result[1][token].item<float>(), -std::numeric_limits<float>::max());
        EXPECT_FLOAT_EQ(result[2][token].item<float>(), 1.0f);
    }
}

TEST_F(ExecOpsTest, testRuntimeApplyPackedMaskLogitsCopiesBackToNonContiguousInput) {
    constexpr int64_t vocab_size = 4;
    auto backing = torch::ones({2, vocab_size + 2}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    auto logits  = backing.narrow(/*dim=*/1, /*start=*/1, /*length=*/vocab_size);
    ASSERT_FALSE(logits.is_contiguous());
    ASSERT_EQ(logits.stride(0), vocab_size + 2);

    auto packed_allow_mask = torch::tensor({1, 8}, torch::kInt32).reshape({2, 1}).to(torch::kCUDA);

    ASSERT_NO_THROW(runtimeApplyPackedMaskLogits(logits, packed_allow_mask, vocab_size));
    runtimeSyncAndCheck();

    auto result = backing.cpu().to(torch::kFloat32).contiguous();
    for (int64_t row = 0; row < result.size(0); ++row) {
        EXPECT_FLOAT_EQ(result[row][0].item<float>(), 1.0f);
        EXPECT_FLOAT_EQ(result[row][vocab_size + 1].item<float>(), 1.0f);
        for (int64_t token = 0; token < vocab_size; ++token) {
            const bool allowed = (row == 0 && token == 0) || (row == 1 && token == 3);
            const auto value   = result[row][token + 1].item<float>();
            if (allowed) {
                EXPECT_FLOAT_EQ(value, 1.0f);
            } else {
                EXPECT_FLOAT_EQ(value, -std::numeric_limits<float>::max());
            }
        }
    }
}

TEST_F(ExecOpsTest, testWriteCacheStorePublishesOnlyCurrentGroupBlockPerRequest) {
    auto store                  = std::make_shared<MockCacheStore>();
    auto inputs                 = makePyCacheStoreInputs(/*base tokens per block=*/2, /*key count=*/4);
    inputs.input_lengths_host   = torch::tensor({2, 1}, torch::kInt32);
    inputs.prefix_lengths_host  = torch::tensor({2, 6}, torch::kInt32);
    inputs.publish_start_tokens = makeNonContiguousVector(torch::tensor({0, 6}, torch::kInt32), /*gap_value=*/0);
    ASSERT_FALSE(inputs.publish_start_tokens.is_contiguous());
    inputs.host_kv_cache_offset  = torch::tensor({{0, 1}, {0, 1}}, torch::kInt32);
    inputs.request_id            = torch::tensor({int64_t(42), int64_t(43)}, torch::kInt64);
    inputs.request_pd_separation = torch::tensor({true, true}, torch::kBool);
    inputs.cache_keys = torch::tensor({{100, 101, 102, 103}, {200, 201, 202, 203}}, torch::kInt64);
    auto config = makeCacheConfig(/*group tokens per block=*/4, 64, 0, 2, "default", 0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL), false, true);
    config.seq_size_per_block = 2;
    torch_ext::LayerKVCache layer;
    layer.kv_cache_base = torch::zeros({2, 64}, torch::kUInt8);
    layer.layer_id      = 0;
    layer.tag           = "default";
    runtimeWriteCacheStore(inputs,
                           layer,
                           config.mainTopology(),
                           config.seq_size_per_block,
                           store,
                           0,
                           0,
                           1,
                           nullptr);
    ASSERT_EQ(store->records.size(), 2u);
    EXPECT_EQ(store->records[0].block_count, 1u);
    EXPECT_EQ(store->records[1].block_count, 1u);
    EXPECT_EQ(store->records[0].blocks.count("kv_" + makeCacheKey(0, "101", 0, "default")), 1u);
    EXPECT_EQ(store->records[1].blocks.count("kv_" + makeCacheKey(0, "203", 0, "default")), 1u);
}

TEST_F(ExecOpsTest, testWriteCacheStoreRejectsUndefinedRequestId) {
    auto inputs       = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/1);
    inputs.request_id = torch::Tensor();
    auto config       = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/1,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({1, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    try {
        runtimeWriteCacheStore(inputs,
                               layer_cache,
                               config.mainTopology(),
                               config.seq_size_per_block,
                               std::make_shared<MockCacheStore>(),
                               /*cache_model_id=*/0,
                               /*cp_rank=*/0,
                               /*cp_size=*/1,
                               nullptr);
        FAIL() << "expected an undefined request_id to fail";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("request_id must be defined"), std::string::npos);
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreRejectsMissingPublishStartTokens) {
    auto inputs = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/1);
    inputs.publish_start_tokens = torch::Tensor();
    auto config = makeCacheConfig(/*tokens_per_block=*/2, /*physical_kv_stride=*/64, 0, 1);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({1, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    EXPECT_ANY_THROW(runtimeWriteCacheStore(inputs,
                                            layer_cache,
                                            config.mainTopology(),
                                            config.seq_size_per_block,
                                            nullptr,
                                            0,
                                            0,
                                            1,
                                            nullptr));
}

TEST_F(ExecOpsTest, testWriteCacheStoreCallbackFailureReachesPublicationWait) {
    auto                    inputs = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/1);
    auto                    config = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/1,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({1, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";
    auto cache_store               = std::make_shared<MockCacheStore>();
    cache_store->store_success     = false;
    cache_store->store_error       = CacheStoreErrorCode::StoreFailed;
    CacheStoreAsyncWriter writer;
    writer.init(/*track_store_completions=*/true);

    EXPECT_NO_THROW(runtimeWriteCacheStore(
        inputs,
        layer_cache,
        config.mainTopology(),
        config.seq_size_per_block,
        cache_store,
        /*cache_model_id=*/0,
        /*cp_rank=*/0,
        /*cp_size=*/1,
        nullptr,
        [&writer](const std::vector<int64_t>&, const std::vector<int32_t>&, const std::string& tag) {
            EXPECT_EQ(tag, "default");
            return writer.registerStoreCompletion();
        }));
    writer.finishSubmissions();
    EXPECT_THROW(writer.waitStoreCompletions(), std::runtime_error);
}

TEST_F(ExecOpsTest, testWriteCacheStoreSynchronousThrowCompletesTokenExactlyOnce) {
    auto                    inputs = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/1);
    auto                    config = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/1,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({1, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";
    auto cache_store               = std::make_shared<MockCacheStore>();
    cache_store->throw_on_store    = true;
    CacheStoreAsyncWriter writer;
    writer.init(/*track_store_completions=*/true);

    EXPECT_THROW(runtimeWriteCacheStore(
                     inputs,
                     layer_cache,
                     config.mainTopology(),
                     config.seq_size_per_block,
                     cache_store,
                     /*cache_model_id=*/0,
                     /*cp_rank=*/0,
                     /*cp_size=*/1,
                     nullptr,
                     [&writer](const std::vector<int64_t>&, const std::vector<int32_t>&, const std::string& tag) {
                         EXPECT_EQ(tag, "default");
                         return writer.registerStoreCompletion();
                     }),
                 std::runtime_error);
    writer.finishSubmissions();
    EXPECT_THROW(writer.waitStoreCompletions(), std::runtime_error);
    EXPECT_NO_THROW(writer.waitStoreCompletions());
}

TEST_F(ExecOpsTest, testWriteCacheStoreDuplicateCallbackDoesNotUnderflow) {
    auto                    inputs = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/1);
    auto                    config = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/1,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base             = torch::zeros({1, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block        = 2;
    layer_cache.layer_id                  = 0;
    layer_cache.tag                       = "default";
    auto cache_store                      = std::make_shared<MockCacheStore>();
    cache_store->duplicate_store_callback = true;
    CacheStoreAsyncWriter writer;
    writer.init(/*track_store_completions=*/true);

    EXPECT_NO_THROW(runtimeWriteCacheStore(
        inputs,
        layer_cache,
        config.mainTopology(),
        config.seq_size_per_block,
        cache_store,
        /*cache_model_id=*/0,
        /*cp_rank=*/0,
        /*cp_size=*/1,
        nullptr,
        [&writer](const std::vector<int64_t>&, const std::vector<int32_t>&, const std::string& tag) {
            EXPECT_EQ(tag, "default");
            return writer.registerStoreCompletion();
        }));
    writer.finishSubmissions();
    EXPECT_NO_THROW(writer.waitStoreCompletions());
}

TEST_F(ExecOpsTest, testWriteCacheStoreZeroSelectedBlocksRegistersNoCompletion) {
    auto inputs = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/1);
    inputs.host_kv_cache_offset.fill_(-1);
    auto                    config = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/1,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base         = torch::zeros({1, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block    = 2;
    layer_cache.layer_id              = 0;
    layer_cache.tag                   = "default";
    auto                  cache_store = std::make_shared<MockCacheStore>();
    CacheStoreAsyncWriter writer;
    writer.init(/*track_store_completions=*/true);

    EXPECT_NO_THROW(runtimeWriteCacheStore(
        inputs,
        layer_cache,
        config.mainTopology(),
        config.seq_size_per_block,
        cache_store,
        /*cache_model_id=*/0,
        /*cp_rank=*/0,
        /*cp_size=*/1,
        nullptr,
        [&writer](const std::vector<int64_t>&, const std::vector<int32_t>&, const std::string& tag) {
            EXPECT_EQ(tag, "default");
            return writer.registerStoreCompletion();
        }));
    writer.finishSubmissions();
    EXPECT_NO_THROW(writer.waitStoreCompletions());
    EXPECT_TRUE(cache_store->records.empty());
}

TEST_F(ExecOpsTest, testWriteCacheStoreTrackedPublicationWithoutCacheStoreThrows) {
    auto                    inputs = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/1);
    auto                    config = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/1,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({1, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";
    CacheStoreAsyncWriter writer;
    writer.init(/*track_store_completions=*/true);

    // Skipping here would leave zero pending callbacks, so the caller's wait
    // would falsely report a successful publication.
    EXPECT_ANY_THROW(runtimeWriteCacheStore(
        inputs,
        layer_cache,
        config.mainTopology(),
        config.seq_size_per_block,
        /*cache_store=*/nullptr,
        /*cache_model_id=*/0,
        /*cp_rank=*/0,
        /*cp_size=*/1,
        nullptr,
        [&writer](const std::vector<int64_t>&, const std::vector<int32_t>&, const std::string& tag) {
            EXPECT_EQ(tag, "default");
            return writer.registerStoreCompletion();
        }));
    writer.finishSubmissions();
    EXPECT_NO_THROW(writer.waitStoreCompletions());
}

TEST_F(ExecOpsTest, testWriteCacheStoreMlaBf16PhysicalViewUsesExplicitStride) {
    // Four physical blocks, each containing four kernel blocks. The old shape heuristic treated the leading
    // dimension as kernel-block count and inflated the physical stride by 4x. Writing two physical blocks also
    // distinguishes the physical page size from the smaller kernel page exposed by LayerKVCache.
    auto kv_cache_base = torch::zeros({4, 8, 16}, torch::kBFloat16);
    expectMlaPhysicalViewUsesExplicitStride(kv_cache_base, /*blocks_to_write=*/2);
}

TEST_F(ExecOpsTest, testWriteCacheStoreMlaFp8PackedPhysicalViewUsesExplicitStride) {
    // Packed FP8 MLA storage contains FP8 NoPE, BF16 RoPE, and scale bytes in the same physical block.
    auto kv_cache_base = torch::zeros({4, 8, 73}, torch::kUInt8);
    expectMlaPhysicalViewUsesExplicitStride(kv_cache_base);
}

TEST_F(ExecOpsTest, testWriteCacheStoreMhaKernelViewKeepsExplicitKvAndScaleStrides) {
    constexpr size_t physical_block_num         = 4;
    constexpr size_t physical_tokens_per_block  = 8;
    constexpr size_t kernel_tokens_per_block    = 2;
    constexpr size_t kernel_blocks_per_physical = physical_tokens_per_block / kernel_tokens_per_block;

    auto physical_kv = torch::zeros(
        {static_cast<int64_t>(physical_block_num), 2, 1, static_cast<int64_t>(physical_tokens_per_block), 4},
        torch::kUInt8);
    auto kernel_kv      = physical_kv.reshape({static_cast<int64_t>(physical_block_num * kernel_blocks_per_physical),
                                          2,
                                          1,
                                          static_cast<int64_t>(kernel_tokens_per_block),
                                          4});
    auto physical_scale = torch::zeros({static_cast<int64_t>(physical_block_num), 32}, torch::kUInt8);
    auto kernel_scale =
        physical_scale.reshape({static_cast<int64_t>(physical_block_num * kernel_blocks_per_physical), 8});

    const size_t kv_stride    = static_cast<size_t>(physical_kv.nbytes()) / physical_block_num;
    const size_t scale_stride = static_cast<size_t>(physical_scale.nbytes()) / physical_block_num;
    auto         cache_store  = std::make_shared<MockCacheStore>();
    auto         inputs       = makePyCacheStoreInputs(physical_tokens_per_block, physical_block_num);
    auto         config       = makeCacheConfig(physical_tokens_per_block, kv_stride, scale_stride, physical_block_num);

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = kernel_kv;
    layer_cache.kv_scale_base      = kernel_scale;
    layer_cache.seq_size_per_block = kernel_tokens_per_block;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    const auto& record = cache_store->records.front();
    ASSERT_EQ(record.block_count, physical_block_num * 4);
    for (size_t block_id = 0; block_id < physical_block_num; ++block_id) {
        const auto cache_key  = cacheKeyAt(inputs, block_id, 0);
        const auto kv_base    = reinterpret_cast<uintptr_t>(physical_kv.data_ptr()) + block_id * kv_stride;
        const auto scale_base = reinterpret_cast<uintptr_t>(physical_scale.data_ptr()) + block_id * scale_stride;
        const std::vector<std::tuple<std::string, uintptr_t, uint32_t>> expected = {
            {"k_" + cache_key, kv_base, static_cast<uint32_t>(kv_stride / 2)},
            {"v_" + cache_key, kv_base + kv_stride / 2, static_cast<uint32_t>(kv_stride / 2)},
            {"k_scale_" + cache_key, scale_base, static_cast<uint32_t>(scale_stride / 2)},
            {"v_scale_" + cache_key, scale_base + scale_stride / 2, static_cast<uint32_t>(scale_stride / 2)},
        };
        for (const auto& [key, addr, len] : expected) {
            const auto it = record.blocks.find(key);
            ASSERT_NE(it, record.blocks.end()) << "missing block " << key;
            EXPECT_EQ(reinterpret_cast<uintptr_t>(it->second.addr), addr);
            EXPECT_EQ(it->second.len, len);
        }
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreP2PPublishesModuleLayerOnNonzeroStage) {
    auto inputs = makePyCacheStoreInputs(256, 4);
    inputs.cache_keys                         = torch::tensor({{int64_t(100), int64_t(101), int64_t(102), int64_t(103)}}, torch::kInt64);
    inputs.request_deadline_ms                = torch::tensor({int64_t(123456)}, torch::kInt64);

    int                  call_count = 0;
    std::vector<int64_t> captured_keys;
    std::vector<int32_t> captured_blocks;
    inputs.p2p_layer_write = [&](int                         module_layer_id,
                                 const std::string&          tag,
                                 const std::vector<int64_t>& keys,
                                 const std::vector<int32_t>& blocks,
                                 int64_t                     request_id,
                                 const std::shared_ptr<torch::Event>&,
                                 int64_t deadline_ms) {
        ++call_count;
        EXPECT_EQ(module_layer_id, 1);
        EXPECT_EQ(tag, "full");
        EXPECT_EQ(request_id, 42);
        EXPECT_EQ(deadline_ms, 123456);
        captured_keys   = keys;
        captured_blocks = blocks;
        return true;
    };

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({16, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 128;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "full";

    auto input_lengths  = torch::tensor({512}, torch::kInt32);
    auto prefix_lengths = torch::tensor({0}, torch::kInt32);
    auto block_ids      = torch::tensor({{11, 13}}, torch::kInt32);
    inputs.input_lengths_host = input_lengths;
    inputs.prefix_lengths_host = prefix_lengths;
    inputs.host_kv_cache_offset = block_ids;
    auto config = makeCacheConfig(128, 64, 0, 16, layer_cache.tag);
    auto topology               = CacheTopology::create(config.mainTopology().groups(), {{0, {"full"}}, {1, {"full"}}});
    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           *topology,
                                           config.seq_size_per_block,
                                           nullptr,
                                           0,
                                           1,
                                           2,
                                           nullptr,
                                           nullptr,
                                           std::nullopt,
                                           std::nullopt,
                                           LayerRange{1, 1}));

    EXPECT_EQ(call_count, 1);
    EXPECT_EQ(captured_keys, (std::vector<int64_t>{101, 103}));
    EXPECT_EQ(captured_blocks, (std::vector<int32_t>{11, 13}));
}

TEST_F(ExecOpsTest, testWriteCacheStorePreservesRequestDeadlinesWithSameRequestId) {
    auto inputs                  = makePyCacheStoreInputs(4, 1);
    inputs.request_id            = torch::tensor({int64_t(42), int64_t(42)}, torch::kInt64);
    inputs.publish_start_tokens  = torch::tensor({0, 0}, torch::kInt32);
    inputs.request_deadline_ms   = torch::tensor({int64_t(123456), int64_t(123457)}, torch::kInt64);
    inputs.request_pd_separation = torch::tensor({true, true}, torch::kBool);
    inputs.cache_keys            = torch::tensor({{int64_t(100)}, {int64_t(200)}}, torch::kInt64);
    std::vector<std::pair<int64_t, int64_t>> published_keys;
    std::vector<std::vector<int32_t>> published_blocks;
    inputs.p2p_layer_write = [&](int,
                                 const std::string&,
                                 const std::vector<int64_t>&,
                                 const std::vector<int32_t>& blocks,
                                 int64_t                     request_id,
                                 const std::shared_ptr<torch::Event>&,
                                 int64_t deadline_ms) {
        published_keys.emplace_back(request_id, deadline_ms);
        published_blocks.push_back(blocks);
        return true;
    };
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({3, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 4;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";
    auto input_lengths             = torch::tensor({4, 4}, torch::kInt32);
    auto prefix_lengths            = torch::tensor({0, 0}, torch::kInt32);
    auto block_ids                 = torch::tensor({{1}, {2}}, torch::kInt32);
    inputs.input_lengths_host = input_lengths;
    inputs.prefix_lengths_host = prefix_lengths;
    inputs.host_kv_cache_offset = block_ids;
    auto config = makeCacheConfig(4, 64, 0, 16, layer_cache.tag);
    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           nullptr,
                                           0,
                                           0,
                                           1,
                                           nullptr));
    EXPECT_EQ(published_keys, (std::vector<std::pair<int64_t, int64_t>>{{42, 123456}, {42, 123457}}));
    EXPECT_EQ(published_blocks, (std::vector<std::vector<int32_t>>{{1}, {2}}));
}

TEST_F(ExecOpsTest, testWriteCacheStoreSkipsEmptyCpProjection) {
    auto inputs = makePyCacheStoreInputs(4, 1);
    inputs.cache_keys              = torch::tensor({{int64_t(100), int64_t(101), int64_t(102), int64_t(103)}}, torch::kInt64);

    int call_count = 0;
    inputs.p2p_layer_write = [&](int,
                                 const std::string&,
                                 const std::vector<int64_t>&,
                                 const std::vector<int32_t>&,
                                 int64_t,
                                 const std::shared_ptr<torch::Event>&,
                                 int64_t) {
        ++call_count;
        return true;
    };

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({1, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 1;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "full";

    auto input_lengths  = torch::tensor({1}, torch::kInt32);
    auto prefix_lengths = torch::tensor({0}, torch::kInt32);
    auto block_ids      = torch::tensor({{0}}, torch::kInt32);
    inputs.input_lengths_host = input_lengths;
    inputs.prefix_lengths_host = prefix_lengths;
    inputs.host_kv_cache_offset = block_ids;
    auto config = makeCacheConfig(1, 64, 0, 16, layer_cache.tag);
    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           nullptr,
                                           0,
                                           3,
                                           4,
                                           nullptr));
    EXPECT_EQ(call_count, 0);
}

TEST_F(ExecOpsTest, testWriteCacheStoreFailsBeforeDispatchingLaterRequestsOnP2PLayerFailure) {
    auto inputs                  = makePyCacheStoreInputs(4, 1);
    inputs.request_id            = torch::tensor({int64_t(42), int64_t(43)}, torch::kInt64);
    inputs.publish_start_tokens  = torch::tensor({0, 0}, torch::kInt32);
    inputs.request_deadline_ms   = torch::tensor({int64_t(123456), int64_t(123457)}, torch::kInt64);
    inputs.request_pd_separation = torch::tensor({true, true}, torch::kBool);
    inputs.cache_keys            = torch::tensor({{int64_t(100)}, {int64_t(200)}}, torch::kInt64);
    std::vector<int64_t> dispatched;
    inputs.p2p_layer_write = [&](int,
                                 const std::string&,
                                 const std::vector<int64_t>&,
                                 const std::vector<int32_t>&,
                                 int64_t request_id,
                                 const std::shared_ptr<torch::Event>&,
                                 int64_t) {
        dispatched.push_back(request_id);
        return request_id != 42;
    };

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({3, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 4;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    inputs.input_lengths_host   = torch::tensor({4, 4}, torch::kInt32);
    inputs.prefix_lengths_host  = torch::tensor({0, 0}, torch::kInt32);
    inputs.host_kv_cache_offset = torch::tensor({{1}, {2}}, torch::kInt32);
    auto config = makeCacheConfig(4, 64, 0, 16, layer_cache.tag);
    EXPECT_THROW(runtimeWriteCacheStore(inputs,
                                        layer_cache,
                                        config.mainTopology(),
                                        config.seq_size_per_block,
                                        nullptr,
                                        0,
                                        0,
                                        1,
                                        nullptr),
                 std::runtime_error);
    EXPECT_EQ(dispatched, (std::vector<int64_t>{42}));
}

TEST_F(ExecOpsTest, testWriteCacheStoreSkipsEmptySparseP2PProjection) {
    auto inputs = makePyCacheStoreInputs(4, 2);
    inputs.cache_keys      = torch::tensor({{int64_t(100), int64_t(101)}}, torch::kInt64);
    int calls = 0;
    inputs.p2p_layer_write = [&](int, const std::string&,
                                 const std::vector<int64_t>&, const std::vector<int32_t>&,
                                 int64_t, const std::shared_ptr<torch::Event>&, int64_t) {
        ++calls;
        return true;
    };

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({2, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 4;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    auto input_lengths  = torch::tensor({8}, torch::kInt32);
    auto prefix_lengths = torch::tensor({0}, torch::kInt32);
    auto block_ids      = torch::tensor({{-1, -1}}, torch::kInt32);

    inputs.input_lengths_host = input_lengths;
    inputs.prefix_lengths_host = prefix_lengths;
    inputs.host_kv_cache_offset = block_ids;
    auto config = makeCacheConfig(4, 64, 0, 16, layer_cache.tag);
    EXPECT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           nullptr,
                                           0,
                                           0,
                                           1,
                                           nullptr));
    EXPECT_EQ(calls, 0);
}

TEST_F(ExecOpsTest, testWriteCacheStoreRejectsNonIntegerP2PCacheKeyTensor) {
    auto inputs = makePyCacheStoreInputs(4, 2);
    inputs.cache_keys      = torch::tensor({{100.f, 101.f}}, torch::kFloat32);
    inputs.p2p_layer_write = [](int,
                                const std::string&,
                                const std::vector<int64_t>&,
                                const std::vector<int32_t>&,
                                int64_t,
                                const std::shared_ptr<torch::Event>&,
                                int64_t) { return true; };

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({2, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 4;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    auto input_lengths  = torch::tensor({8}, torch::kInt32);
    auto prefix_lengths = torch::tensor({0}, torch::kInt32);
    auto block_ids      = torch::tensor({{0, 1}}, torch::kInt32);

    inputs.input_lengths_host = input_lengths;
    inputs.prefix_lengths_host = prefix_lengths;
    inputs.host_kv_cache_offset = block_ids;
    auto config = makeCacheConfig(4, 64, 0, 16, layer_cache.tag);
    EXPECT_THROW(runtimeWriteCacheStore(inputs,
                                        layer_cache,
                                        config.mainTopology(),
                                        config.seq_size_per_block,
                                        nullptr,
                                        0,
                                        0,
                                        1,
                                        nullptr),
                 std::runtime_error);
}

TEST_F(ExecOpsTest, testWriteCacheStoreRejectsMissingP2PCacheKeys) {
    auto inputs = makePyCacheStoreInputs(4, 2);
    inputs.cache_keys = torch::empty({1, 0}, torch::kInt64);
    inputs.p2p_layer_write = [](int,
                                const std::string&,
                                const std::vector<int64_t>&,
                                const std::vector<int32_t>&,
                                int64_t,
                                const std::shared_ptr<torch::Event>&,
                                int64_t) { return true; };

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({2, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 4;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    auto input_lengths  = torch::tensor({8}, torch::kInt32);
    auto prefix_lengths = torch::tensor({0}, torch::kInt32);
    auto block_ids      = torch::tensor({{0, 1}}, torch::kInt32);

    inputs.input_lengths_host = input_lengths;
    inputs.prefix_lengths_host = prefix_lengths;
    inputs.host_kv_cache_offset = block_ids;
    auto config = makeCacheConfig(4, 64, 0, 16, layer_cache.tag);
    EXPECT_THROW(runtimeWriteCacheStore(inputs,
                                        layer_cache,
                                        config.mainTopology(),
                                        config.seq_size_per_block,
                                        nullptr,
                                        0,
                                        0,
                                        1,
                                        nullptr),
                 std::runtime_error);
}

TEST_F(ExecOpsTest, testWriteCacheStoreSharedPoolUsesPhysicalBlockStrideInsteadOfLayerViewStride) {
    constexpr size_t physical_block_num        = 4;
    constexpr size_t physical_tokens_per_block = 8;
    constexpr size_t group_block_stride        = 64;
    auto             kv_cache_base             = torch::zeros(
        {static_cast<int64_t>(physical_block_num), static_cast<int64_t>(group_block_stride)}, torch::kUInt8);
    auto cache_store = std::make_shared<MockCacheStore>();
    auto inputs      = makePyCacheStoreInputs(physical_tokens_per_block, physical_block_num);
    auto config      = makeCacheConfig(physical_tokens_per_block,
                                  group_block_stride,
                                  /*physical_scale_stride=*/0,
                                  physical_block_num,
                                  "linear",
                                  /*layer_id=*/1,
                                  defaultCacheGroupPolicy(CacheGroupType::LINEAR),
                                  /*add_dummy_group=*/true);

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = kv_cache_base;
    layer_cache.seq_size_per_block = physical_tokens_per_block;
    layer_cache.layer_id           = 1;
    layer_cache.tag                = "linear";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    const auto& record = cache_store->records.front();
    ASSERT_EQ(record.block_count, 1u);
    const std::string key = "kv_" + cacheKeyAt(inputs, physical_block_num - 1, 1, "linear");
    const auto        it  = record.blocks.find(key);
    ASSERT_NE(it, record.blocks.end());
    EXPECT_EQ(reinterpret_cast<uintptr_t>(it->second.addr),
              reinterpret_cast<uintptr_t>(kv_cache_base.data_ptr()) + (physical_block_num - 1) * group_block_stride);
    EXPECT_EQ(it->second.len, group_block_stride);
    EXPECT_LE(reinterpret_cast<uintptr_t>(it->second.addr) + it->second.len,
              reinterpret_cast<uintptr_t>(kv_cache_base.data_ptr()) + kv_cache_base.nbytes());
}

TEST_F(ExecOpsTest, testWriteCacheStoreCpStateSendsCompleteRankLocalRow) {
    constexpr size_t base_tokens_per_block  = 2;
    constexpr size_t group_tokens_per_block = 4;
    constexpr size_t physical_row_stride    = 40;
    constexpr size_t cache_key_count        = 4;

    auto cache_store          = std::make_shared<MockCacheStore>();
    auto inputs               = makePyCacheStoreInputs(base_tokens_per_block, cache_key_count);
    auto state_policy         = defaultCacheGroupPolicy(CacheGroupType::SWA);
    state_policy.cp_slice     = CpBlockSliceMode::PAYLOAD_BYTES;
    auto config               = makeCacheConfig(group_tokens_per_block,
                                  physical_row_stride,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/2,
                                  "state",
                                  /*layer_id=*/2,
                                  state_policy,
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/false,
                                  /*transfer_kv_bytes=*/physical_row_stride,
                                  /*transfer_scale_bytes=*/0,
                                  /*opaque_store=*/true);
    config.seq_size_per_block = base_tokens_per_block;

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({2, static_cast<int64_t>(physical_row_stride)}, torch::kUInt8);
    layer_cache.seq_size_per_block = group_tokens_per_block;
    layer_cache.layer_id           = 2;
    layer_cache.tag                = "state";

    inputs.input_lengths_host   = torch::tensor({6}, torch::kInt32);
    inputs.prefix_lengths_host  = torch::tensor({2}, torch::kInt32);
    inputs.host_kv_cache_offset = torch::tensor({{0, 1}}, torch::kInt32);

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/1,
                                           /*cp_size=*/2,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    const auto& record = cache_store->records.front();
    ASSERT_EQ(record.blocks.size(), 2u);
    const auto base_addr = reinterpret_cast<uintptr_t>(layer_cache.kv_cache_base.data_ptr());
    for (size_t local_block = 0; local_block < 2; ++local_block) {
        const size_t key_index = 1 + local_block * 2;
        const auto   key       = "kv_" + cacheKeyAt(inputs, key_index, layer_cache.layer_id, layer_cache.tag);
        const auto   it        = record.blocks.find(key);
        ASSERT_NE(it, record.blocks.end()) << "missing block " << key;
        EXPECT_EQ(reinterpret_cast<uintptr_t>(it->second.addr), base_addr + local_block * physical_row_stride);
        EXPECT_EQ(it->second.len, physical_row_stride);
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreCpSingleTokenBlocksUseCanonicalKeys) {
    constexpr size_t tokens_per_block = 1;
    constexpr size_t row_stride       = 16;
    constexpr size_t cache_key_count  = 6;
    constexpr size_t local_block_num  = 3;

    auto cache_store = std::make_shared<MockCacheStore>();
    auto inputs      = makePyCacheStoreInputs(tokens_per_block, cache_key_count);
    auto config      = makeCacheConfig(tokens_per_block,
                                  row_stride,
                                  /*physical_scale_stride=*/0,
                                  local_block_num,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base =
        torch::zeros({static_cast<int64_t>(local_block_num), static_cast<int64_t>(row_stride)}, torch::kUInt8);
    layer_cache.seq_size_per_block = tokens_per_block;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    inputs.host_kv_cache_offset = torch::arange(static_cast<int64_t>(local_block_num), torch::kInt32).reshape({1, -1});

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/1,
                                           /*cp_size=*/2,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    const auto& record = cache_store->records.front();
    ASSERT_EQ(record.blocks.size(), local_block_num);
    const auto base_addr = reinterpret_cast<uintptr_t>(layer_cache.kv_cache_base.data_ptr());
    for (size_t local_block = 0; local_block < local_block_num; ++local_block) {
        const size_t key_index = local_block * 2 + 1;
        const auto   key       = "kv_" + cacheKeyAt(inputs, key_index, layer_cache.layer_id, layer_cache.tag);
        const auto   it        = record.blocks.find(key);
        ASSERT_NE(it, record.blocks.end()) << "missing block " << key;
        EXPECT_EQ(reinterpret_cast<uintptr_t>(it->second.addr), base_addr + local_block * row_stride);
        EXPECT_EQ(it->second.len, row_stride);
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreUnscaledCpSwaKeepsFlatTailSlots) {
    constexpr size_t tokens_per_block = 4;
    constexpr size_t row_stride       = 16;
    constexpr size_t cache_key_count  = 5;

    auto cache_store = std::make_shared<MockCacheStore>();
    auto inputs      = makePyCacheStoreInputs(tokens_per_block, cache_key_count);
    auto config      = makeCacheConfig(tokens_per_block,
                                  row_stride,
                                  /*physical_scale_stride=*/0,
                                  cache_key_count,
                                  "state",
                                  /*layer_id=*/1,
                                  defaultCacheGroupPolicy(CacheGroupType::SWA),
                                  /*add_dummy_group=*/true,
                                  /*mla_cache=*/false,
                                  /*transfer_kv_bytes=*/row_stride,
                                  /*transfer_scale_bytes=*/0,
                                  /*opaque_store=*/true);

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base =
        torch::zeros({static_cast<int64_t>(cache_key_count), static_cast<int64_t>(row_stride)}, torch::kUInt8);
    layer_cache.seq_size_per_block = tokens_per_block;
    layer_cache.layer_id           = 1;
    layer_cache.tag                = "state";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/1,
                                           /*cp_size=*/2,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    const auto& record = cache_store->records.front();
    ASSERT_EQ(record.blocks.size(), 2u);
    for (size_t key_index : {size_t(3), size_t(4)}) {
        const auto key = "kv_" + cacheKeyAt(inputs, key_index, layer_cache.layer_id, layer_cache.tag);
        EXPECT_NE(record.blocks.find(key), record.blocks.end());
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreCpRoundRobinUsesRealRequestKeyCount) {
    constexpr size_t tokens_per_block = 4;
    constexpr size_t row_stride       = 16;
    constexpr size_t cache_key_count  = 6;
    constexpr size_t local_block_num  = 3;

    auto cache_store = std::make_shared<MockCacheStore>();
    auto inputs      = makePyCacheStoreInputs(tokens_per_block, cache_key_count);
    auto config      = makeCacheConfig(tokens_per_block,
                                  row_stride,
                                  /*physical_scale_stride=*/0,
                                  local_block_num,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base =
        torch::zeros({static_cast<int64_t>(local_block_num), static_cast<int64_t>(row_stride)}, torch::kUInt8);
    layer_cache.seq_size_per_block = tokens_per_block;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    inputs.input_lengths_host   = torch::tensor({22}, torch::kInt32);
    inputs.host_kv_cache_offset = torch::arange(static_cast<int64_t>(local_block_num), torch::kInt32).reshape({1, -1});

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/2,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    const auto& record = cache_store->records.front();
    ASSERT_EQ(record.blocks.size(), local_block_num);
    const auto base_addr = reinterpret_cast<uintptr_t>(layer_cache.kv_cache_base.data_ptr());
    for (size_t local_block = 0; local_block < local_block_num; ++local_block) {
        const size_t key_index = local_block * 2;
        const auto   key       = "kv_" + cacheKeyAt(inputs, key_index, layer_cache.layer_id, layer_cache.tag);
        const auto   it        = record.blocks.find(key);
        ASSERT_NE(it, record.blocks.end()) << "missing block " << key;
        EXPECT_EQ(reinterpret_cast<uintptr_t>(it->second.addr), base_addr + local_block * row_stride);
        EXPECT_EQ(it->second.len, row_stride);
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreCpRoundRobinIgnoresPaddedBatchKeys) {
    constexpr size_t tokens_per_block = 4;
    constexpr size_t row_stride       = 16;
    constexpr size_t local_block_num  = 3;

    torch_ext::PyCacheStoreInputs inputs;
    inputs.input_lengths_host    = torch::tensor({8, 20}, torch::kInt32);
    inputs.prefix_lengths_host   = torch::tensor({0, 0}, torch::kInt32);
    inputs.publish_start_tokens  = torch::tensor({0, 0}, torch::kInt32);
    inputs.host_kv_cache_offset  = torch::tensor({{0, 1, 2}, {0, 1, 2}}, torch::kInt32);
    inputs.request_id            = torch::tensor({int64_t(42), int64_t(43)}, torch::kInt64);
    inputs.request_pd_separation = torch::tensor({true, true}, torch::kBool);
    inputs.cache_keys            = torch::tensor({{100, 101, 0, 0, 0}, {200, 201, 202, 203, 204}}, torch::kInt64);
    auto config                  = makeCacheConfig(tokens_per_block,
                                  row_stride,
                                  /*physical_scale_stride=*/0,
                                  local_block_num,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base =
        torch::zeros({static_cast<int64_t>(local_block_num), static_cast<int64_t>(row_stride)}, torch::kUInt8);
    layer_cache.seq_size_per_block = tokens_per_block;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";
    auto cache_store               = std::make_shared<MockCacheStore>();

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/2,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 2u);
    EXPECT_EQ(cache_store->records[0].blocks.size(), 1u);
    EXPECT_NE(cache_store->records[0].blocks.find("kv_" + makeCacheKey(0, "100", 0, "default")),
              cache_store->records[0].blocks.end());
    EXPECT_EQ(cache_store->records[1].blocks.size(), 3u);
    for (const auto key : {200, 202, 204}) {
        EXPECT_NE(cache_store->records[1].blocks.find("kv_" + makeCacheKey(0, std::to_string(key), 0, "default")),
                  cache_store->records[1].blocks.end());
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreHeterogeneousGroupUsesEndpointKeys) {
    constexpr size_t base_tokens_per_block  = 1;
    constexpr size_t group_tokens_per_block = 2;
    constexpr size_t row_stride             = 16;
    constexpr size_t cache_key_count        = 5;
    constexpr size_t group_block_count      = 3;

    auto cache_store          = std::make_shared<MockCacheStore>();
    auto inputs               = makePyCacheStoreInputs(base_tokens_per_block, cache_key_count);
    auto config               = makeCacheConfig(group_tokens_per_block,
                                  row_stride,
                                  /*physical_scale_stride=*/0,
                                  group_block_count,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);
    config.seq_size_per_block = base_tokens_per_block;

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base =
        torch::zeros({static_cast<int64_t>(group_block_count), static_cast<int64_t>(row_stride)}, torch::kUInt8);
    layer_cache.seq_size_per_block = group_tokens_per_block;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";
    inputs.host_kv_cache_offset =
        torch::arange(static_cast<int64_t>(group_block_count), torch::kInt32).reshape({1, -1});

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    const auto& record    = cache_store->records.front();
    const auto  base_addr = reinterpret_cast<uintptr_t>(layer_cache.kv_cache_base.data_ptr());
    for (size_t group_block = 0; group_block < group_block_count; ++group_block) {
        const size_t key_index = std::min((group_block + 1) * 2, cache_key_count) - 1;
        const auto   key       = "kv_" + cacheKeyAt(inputs, key_index, layer_cache.layer_id, layer_cache.tag);
        const auto   it        = record.blocks.find(key);
        ASSERT_NE(it, record.blocks.end()) << "missing block " << key;
        EXPECT_EQ(reinterpret_cast<uintptr_t>(it->second.addr), base_addr + group_block * row_stride);
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreCpHeterogeneousGroupUsesOneLocalEndpointPerRank) {
    constexpr size_t base_tokens_per_block  = 1;
    constexpr size_t group_tokens_per_block = 4;
    constexpr size_t row_stride             = 16;
    constexpr size_t cache_key_count        = 8;

    auto inputs                 = makePyCacheStoreInputs(base_tokens_per_block, cache_key_count);
    inputs.host_kv_cache_offset = torch::tensor({{0}}, torch::kInt32);
    auto config                 = makeCacheConfig(group_tokens_per_block,
                                  row_stride,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/1,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);
    config.seq_size_per_block   = base_tokens_per_block;

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({1, static_cast<int64_t>(row_stride)}, torch::kUInt8);
    layer_cache.seq_size_per_block = group_tokens_per_block;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    for (int cp_rank = 0; cp_rank < 2; ++cp_rank) {
        auto cache_store = std::make_shared<MockCacheStore>();
        ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                               layer_cache,
                                               config.mainTopology(),
                                               config.seq_size_per_block,
                                               cache_store,
                                               /*cache_model_id=*/0,
                                               cp_rank,
                                               /*cp_size=*/2,
                                               nullptr));

        ASSERT_EQ(cache_store->records.size(), 1u);
        const auto&  record    = cache_store->records.front();
        const size_t key_index = cp_rank == 0 ? 3 : 7;
        const auto   key       = "kv_" + cacheKeyAt(inputs, key_index, layer_cache.layer_id, layer_cache.tag);
        ASSERT_EQ(record.blocks.size(), 1u);
        EXPECT_NE(record.blocks.find(key), record.blocks.end());
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreFailureBufferContainsEveryBlockKey) {
    rtp_llm::test::TestLogCapture log_capture("write_cache_failure");
    constexpr size_t              block_num        = 2;
    constexpr size_t              tokens_per_block = 4;
    constexpr size_t              kv_stride        = 16;
    auto                          cache_store      = std::make_shared<MockCacheStore>();
    cache_store->store_success                     = false;
    cache_store->store_error                       = CacheStoreErrorCode::StoreFailed;
    auto inputs                                    = makePyCacheStoreInputs(tokens_per_block, block_num);
    auto config                                    = makeCacheConfig(tokens_per_block,
                                  kv_stride,
                                  /*physical_scale_stride=*/0,
                                  block_num,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({2, 16}, torch::kUInt8);
    layer_cache.seq_size_per_block = tokens_per_block;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    ASSERT_EQ(cache_store->records[0].blocks.size(), block_num);
    const auto log_content = log_capture.content();
    EXPECT_NE(log_content.find("PD_CACHE_KEY_WRITE_FAILED"), std::string::npos);
    for (size_t block_id = 0; block_id < block_num; ++block_id) {
        const auto key = "kv_" + cacheKeyAt(inputs, block_id, 0);
        EXPECT_NE(cache_store->records[0].blocks.find(key), cache_store->records[0].blocks.end());
        EXPECT_NE(log_content.find(key), std::string::npos);
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreSuccessDoesNotLogBlockKeys) {
    rtp_llm::test::TestLogCapture log_capture("write_cache_success");
    constexpr size_t              block_num        = 2;
    constexpr size_t              tokens_per_block = 4;
    auto                          cache_store      = std::make_shared<MockCacheStore>();
    auto                          inputs           = makePyCacheStoreInputs(tokens_per_block, block_num);
    auto                          config           = makeCacheConfig(tokens_per_block,
                                  /*physical_kv_stride=*/16,
                                  /*physical_scale_stride=*/0,
                                  block_num,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);

    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({2, 16}, torch::kUInt8);
    layer_cache.seq_size_per_block = tokens_per_block;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    const auto log_content = log_capture.content();
    EXPECT_EQ(log_content.find("PD_CACHE_KEY_WRITE_FAILED"), std::string::npos);
    for (size_t block_id = 0; block_id < block_num; ++block_id) {
        EXPECT_EQ(log_content.find(cacheKeyAt(inputs, block_id, 0)), std::string::npos);
    }
}

TEST_F(ExecOpsTest, testLoadContextFailureDebugInfoContainsEveryBlockKey) {
    auto cache_store          = std::make_shared<MockCacheStore>();
    cache_store->load_success = false;
    cache_store->load_error   = CacheStoreErrorCode::LoadConnectFailed;

    auto request_buffer = std::make_shared<RequestBlockBuffer>("request", "request-0");
    request_buffer->addBlock(
        "kv_key_0", std::shared_ptr<void>(reinterpret_cast<void*>(1), [](void*) {}), 1, true, true);
    request_buffer->addBlock(
        "kv_key_1", std::shared_ptr<void>(reinterpret_cast<void*>(2), [](void*) {}), 1, true, true);

    auto load_context = std::make_shared<LoadContext>(cache_store, /*combine_load=*/false);
    load_context->load(
        {request_buffer},
        "127.0.0.1",
        /*port=*/1,
        /*rdma_port=*/2,
        /*timeout_ms=*/1000,
        []() { return false; },
        /*partition_count=*/1,
        /*partition_id=*/0);
    load_context->waitDone();

    ASSERT_FALSE(load_context->success());
    const auto debug_infos = load_context->failedBlockDebugInfos();
    ASSERT_EQ(debug_infos.size(), 1u);
    EXPECT_NE(debug_infos[0].find("kv_key_0"), std::string::npos);
    EXPECT_NE(debug_infos[0].find("kv_key_1"), std::string::npos);
}

TEST_F(ExecOpsTest, testWriteCacheStoreTag_LinearGroup) {
    auto                    cache_store = std::make_shared<MockCacheStore>();
    auto                    inputs      = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/3);
    auto                    config      = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/3,
                                  "linear",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::LINEAR),
                                  /*add_dummy_group=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({3, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "linear";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u) << "Expected exactly one store() call for the single request";
    EXPECT_EQ(cache_store->records[0].block_count, 1u) << "LINEAR policy should store only its active tail block";
    ASSERT_EQ(cache_store->records[0].block_keys.size(), 1u);
    EXPECT_EQ(cache_store->records[0].block_keys[0].rfind("kv_", 0), 0u)
        << "Hybrid cache-store must write opaque kv_ keys even when use_opaque_kv_cache_store=false";
}

TEST_F(ExecOpsTest, testWriteCacheStoreLinearPublishesOnlyPackedBlock) {
    for (const int cp_size : {1, 4, 8}) {
        for (const bool enabled : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "cp_size=" << cp_size << " enabled=" << enabled);
            LinearAttentionConfig linear;
            linear.linear_num_key_heads = linear.linear_num_value_heads = 16;
            linear.linear_key_head_dim = linear.linear_value_head_dim = 2;
            linear.linear_conv_kernel_dim                             = 3;
            linear.ssm_state_dtype                                    = DataType::TYPE_FP32;
            linear.conv_state_dtype                                   = DataType::TYPE_BF16;
            ParallelismConfig parallelism;
            parallelism.tp_size = cp_size;
            SpecBuildContext context;
            context.dtype                   = DataType::TYPE_BF16;
            context.seq_size_per_block      = 2;
            context.linear_attention_config = &linear;
            context.parallelism_config      = &parallelism;
            KVCacheSpecDesc desc;
            desc.tag              = "linear";
            desc.cache_type       = KVCacheSpecType::LinearAttention;
            desc.tp_transfer_mode = enabled ? TpCacheTransferMode::LINEAR_QKV : TpCacheTransferMode::LEGACY;
            auto spec             = std::dynamic_pointer_cast<LinearKVCacheSpec>(SpecBuilder::build(desc, context));
            ASSERT_NE(spec, nullptr);
            EXPECT_EQ(spec->tp_transfer.mode, desc.tp_transfer_mode);
            auto cloned = std::dynamic_pointer_cast<LinearKVCacheSpec>(spec->clone());
            ASSERT_NE(cloned, nullptr);
            EXPECT_EQ(cloned->tp_transfer.mode, desc.tp_transfer_mode);

            CacheConfig config;
            config.seq_size_per_block                          = 2;
            GroupBase group;
            group.tag       = "linear";
            group.spec      = spec;
            group.policy    = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
            group.block_num = 1;
            LayerBase layer;
            layer.layer_id   = 0;
            layer.group_tags = {"linear"};
            config.setTopology(0, {group}, {layer});
            ::rtp_llm::test::setTestModuleAttributes(config, DataType::TYPE_INVALID, false, false, false, true);
            auto                    inputs = makePyCacheStoreInputs(2, 1);
            auto                    store  = std::make_shared<MockCacheStore>();
            torch_ext::LayerKVCache cache;
            cache.layer_id           = 0;
            cache.tag                = "linear";
            cache.seq_size_per_block = 2;
            cache.kv_cache_base      = torch::zeros({1, static_cast<int64_t>(spec->block_size_bytes())}, torch::kUInt8);
            ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                                   cache,
                                                   config.mainTopology(),
                                                   config.seq_size_per_block,
                                                   store,
                                                   0,
                                                   0,
                                                   cp_size,
                                                   nullptr));
            ASSERT_EQ(store->records.size(), 1u);
            const auto  key    = cacheKeyAt(inputs, 0, 0, "linear");
            const auto& blocks = store->records[0].blocks;
            ASSERT_EQ(blocks.count("kv_" + key), 1u);
            EXPECT_EQ(blocks.at("kv_" + key).len, spec->block_size_bytes());
            EXPECT_EQ(blocks.size(), 1u);
        }
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreTag_FullGroup) {
    auto                    cache_store = std::make_shared<MockCacheStore>();
    auto                    inputs      = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/3);
    auto                    config      = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/3,
                                  "full",
                                  /*layer_id=*/1,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({3, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 1;
    layer_cache.tag                = "full";

    size_t registrar_calls = 0;
    ASSERT_NO_THROW(runtimeWriteCacheStore(
        inputs,
        layer_cache,
        config.mainTopology(),
        config.seq_size_per_block,
        cache_store,
        /*cache_model_id=*/0,
        /*cp_rank=*/0,
        /*cp_size=*/1,
        nullptr,
        [&registrar_calls](const std::vector<int64_t>&, const std::vector<int32_t>&, const std::string& tag) {
            ++registrar_calls;
            EXPECT_EQ(tag, "full");
            return CacheStoreCompletionCallback{};
        }));
    EXPECT_EQ(registrar_calls, 1u);

    ASSERT_EQ(cache_store->records.size(), 1u);
    EXPECT_EQ(cache_store->records[0].block_count, 3u)
        << "Layer 1 -> group 1 (FULL): all 3 blocks should be stored as opaque kv entries";
    EXPECT_EQ(countKeyPrefix(cache_store->records[0].block_keys, "kv_"), 3u);
}

TEST_F(ExecOpsTest, testWriteCacheStoreSameLayerRoutesByTag) {
    constexpr size_t tokens_per_block = 2;
    constexpr size_t block_num        = 3;
    constexpr size_t block_stride     = 64;

    CacheConfig config;
    config.seq_size_per_block    = tokens_per_block;

    auto make_group = [](const std::string& tag, CacheGroupType type) {
        GroupBase group;
        group.tag       = tag;
        group.spec      = makeTestSpec(tag, tokens_per_block, false);
        group.policy    = defaultCacheGroupPolicy(type);
        group.block_num = block_num;
        test::setGroupLayout(group, block_stride, 0);
        return group;
    };
    config.setTopology(0,
                       {make_group("linear", CacheGroupType::LINEAR), make_group("full", CacheGroupType::FULL)},
                       {{0, {"linear", "full"}}});

    auto                    inputs = makePyCacheStoreInputs(tokens_per_block, block_num);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({3, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = tokens_per_block;
    layer_cache.layer_id           = 0;

    auto linear_store = std::make_shared<MockCacheStore>();
    layer_cache.tag   = "linear";
    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           linear_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));
    ASSERT_EQ(linear_store->records.size(), 1u);
    EXPECT_EQ(linear_store->records[0].block_count, 1u);

    auto full_store = std::make_shared<MockCacheStore>();
    layer_cache.tag = "full";
    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           full_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));
    ASSERT_EQ(full_store->records.size(), 1u);
    EXPECT_EQ(full_store->records[0].block_count, block_num);
}

TEST_F(ExecOpsTest, testWriteCacheStoreRejectsNonLocalBlockTable) {
    auto cache_store               = std::make_shared<MockCacheStore>();
    auto inputs                    = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/3);
    inputs.host_kv_cache_offset    = torch::ones({2, 1, 3}, torch::kInt32);
    auto                    config = makeCacheConfig(/*tokens_per_block=*/2, /*physical_kv_stride=*/64, 0, 3);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({3, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    EXPECT_ANY_THROW(runtimeWriteCacheStore(inputs,
                                            layer_cache,
                                            config.mainTopology(),
                                            config.seq_size_per_block,
                                            cache_store,
                                            /*cache_model_id=*/0,
                                            /*cp_rank=*/0,
                                            /*cp_size=*/1,
                                            nullptr));
}

TEST_F(ExecOpsTest, testWriteCacheStoreTag_LocalOffset) {
    auto                    cache_store = std::make_shared<MockCacheStore>();
    auto                    inputs      = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/3);
    auto                    config      = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/3,
                                  "full",
                                  /*layer_id=*/1,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({3, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 1;
    layer_cache.tag                = "full";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    EXPECT_EQ(cache_store->records[0].block_count, 3u)
        << "2-D path, layer 1 -> group 1 (FULL): all 3 blocks should be stored as opaque kv entries";
    EXPECT_EQ(countKeyPrefix(cache_store->records[0].block_keys, "kv_"), 3u);
}

TEST_F(ExecOpsTest, testWriteCacheStoreSkipsNullPhysicalBlocks) {
    auto cache_store               = std::make_shared<MockCacheStore>();
    auto inputs                    = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/3);
    inputs.host_kv_cache_offset    = torch::tensor({{0, -1, 1}}, torch::kInt32);
    inputs.publish_start_tokens    = torch::tensor({0}, torch::kInt32);
    auto                    config = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/2,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({2, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    EXPECT_EQ(cache_store->records[0].block_count, 2u);
    EXPECT_NE(cache_store->records[0].blocks.find("kv_" + cacheKeyAt(inputs, 0, 0)),
              cache_store->records[0].blocks.end());
    EXPECT_EQ(cache_store->records[0].blocks.find("kv_" + cacheKeyAt(inputs, 1, 0)),
              cache_store->records[0].blocks.end());
    EXPECT_NE(cache_store->records[0].blocks.find("kv_" + cacheKeyAt(inputs, 2, 0)),
              cache_store->records[0].blocks.end());
}

TEST_F(ExecOpsTest, testWriteCacheStoreDefersMaskedCyclicRowsUntilFinalChunk) {
    for (const auto type : {CacheGroupType::SWA, CacheGroupType::LINEAR}) {
        for (int rank : {0, 1}) {
            auto inputs                 = makePyCacheStoreInputs(2, 2);
            inputs.host_kv_cache_offset = torch::tensor({{-1, -1}}, torch::kInt32);
            auto config = makeCacheConfig(2, 64, 0, 2, "cyclic", 0, defaultCacheGroupPolicy(type), false, true);
            torch_ext::LayerKVCache layer_cache;
            layer_cache.kv_cache_base      = torch::zeros({2, 64}, torch::kUInt8);
            layer_cache.seq_size_per_block = 2;
            layer_cache.layer_id           = 0;
            layer_cache.tag                = "cyclic";
            int publications               = 0;
            inputs.p2p_layer_write         = [&](int,
                                         const std::string&,
                                         const std::vector<int64_t>& keys,
                                         const std::vector<int32_t>& blocks,
                                         int64_t,
                                         const std::shared_ptr<torch::Event>&,
                                         int64_t) {
                ++publications;
                EXPECT_FALSE(keys.empty());
                EXPECT_FALSE(blocks.empty());
                for (auto block : blocks) {
                    EXPECT_GE(block, 0);
                }
                return true;
            };
            ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                                   layer_cache,
                                                   config.mainTopology(),
                                                   config.seq_size_per_block,
                                                   nullptr,
                                                   0,
                                                   rank,
                                                   2,
                                                   nullptr));
            EXPECT_EQ(publications, 0);
            inputs.host_kv_cache_offset = torch::tensor({{0, 1}}, torch::kInt32);
            ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                                   layer_cache,
                                                   config.mainTopology(),
                                                   config.seq_size_per_block,
                                                   nullptr,
                                                   0,
                                                   rank,
                                                   2,
                                                   nullptr));
            EXPECT_EQ(publications, 1);
        }
    }
}

TEST_F(ExecOpsTest, testWriteCacheStoreUsesDecoderOffsetForContextBlockRow) {
    auto cache_store               = std::make_shared<MockCacheStore>();
    auto inputs                    = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/2);
    inputs.input_lengths_host      = torch::tensor({1, 4}, torch::kInt32);
    inputs.host_kv_cache_offset    = torch::tensor({{1, 1}, {0, 1}}, torch::kInt32);
    auto                    config = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/2,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({2, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    const auto second_key = "kv_" + cacheKeyAt(inputs, 1, 0);
    ASSERT_NE(cache_store->records[0].blocks.find(second_key), cache_store->records[0].blocks.end());
    EXPECT_EQ(reinterpret_cast<uintptr_t>(cache_store->records[0].blocks.at(second_key).addr),
              reinterpret_cast<uintptr_t>(layer_cache.kv_cache_base.data_ptr()) + 64);
}

TEST_F(ExecOpsTest, testWriteCacheStoreUsesCacheModelIdInKeyNamespace) {
    constexpr size_t        cache_model_id = 23;
    auto                    cache_store    = std::make_shared<MockCacheStore>();
    auto                    inputs         = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/1);
    auto                    config         = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  0,
                                  1,
                                  "default",
                                  0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  false,
                                  true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({1, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           cache_model_id,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 1u);
    EXPECT_NE(cache_store->records[0].blocks.find("kv_" + cacheKeyAt(inputs, 0, 0, "default", cache_model_id)),
              cache_store->records[0].blocks.end());
}

TEST_F(ExecOpsTest, testWriteCacheStoreReadsNonContiguousHostMetadata) {
    auto cache_store             = std::make_shared<MockCacheStore>();
    auto inputs                  = makePyCacheStoreInputs(/*tokens_per_block=*/2, /*block_num=*/1);
    inputs.input_lengths_host    = torch::tensor({2, 2}, torch::kInt32);
    inputs.prefix_lengths_host   = torch::tensor({0, 0}, torch::kInt32);
    inputs.publish_start_tokens  = torch::tensor({0, 0}, torch::kInt32);
    inputs.host_kv_cache_offset  = torch::tensor({{0}, {1}}, torch::kInt32);
    inputs.request_id            = torch::tensor({int64_t(42), int64_t(43)}, torch::kInt64);
    inputs.request_pd_separation = torch::tensor({true, true}, torch::kBool);
    inputs.cache_keys            = torch::tensor({{int64_t(100)}, {int64_t(200)}}, torch::kInt64);

    inputs.host_kv_cache_offset  = makeNonContiguousMatrix(inputs.host_kv_cache_offset, /*gap_value=*/99);
    inputs.input_lengths_host    = makeNonContiguousVector(inputs.input_lengths_host, /*gap_value=*/0);
    inputs.prefix_lengths_host   = makeNonContiguousVector(inputs.prefix_lengths_host, /*gap_value=*/1);
    inputs.request_id            = makeNonContiguousVector(inputs.request_id, /*gap_value=*/999);
    inputs.request_pd_separation = makeNonContiguousVector(inputs.request_pd_separation, /*gap_value=*/false);
    inputs.cache_keys            = makeNonContiguousMatrix(inputs.cache_keys, /*gap_value=*/999);
    ASSERT_FALSE(inputs.host_kv_cache_offset.is_contiguous());
    ASSERT_FALSE(inputs.input_lengths_host.is_contiguous());
    ASSERT_FALSE(inputs.prefix_lengths_host.is_contiguous());
    ASSERT_FALSE(inputs.request_id.is_contiguous());
    ASSERT_FALSE(inputs.request_pd_separation.is_contiguous());
    ASSERT_FALSE(inputs.cache_keys.is_contiguous());

    auto                    config = makeCacheConfig(/*tokens_per_block=*/2,
                                  /*physical_kv_stride=*/64,
                                  /*physical_scale_stride=*/0,
                                  /*block_num=*/2,
                                  "default",
                                  /*layer_id=*/0,
                                  defaultCacheGroupPolicy(CacheGroupType::FULL),
                                  /*add_dummy_group=*/false,
                                  /*mla_cache=*/true);
    torch_ext::LayerKVCache layer_cache;
    layer_cache.kv_cache_base      = torch::zeros({2, 64}, torch::kUInt8);
    layer_cache.seq_size_per_block = 2;
    layer_cache.layer_id           = 0;
    layer_cache.tag                = "default";

    ASSERT_NO_THROW(runtimeWriteCacheStore(inputs,
                                           layer_cache,
                                           config.mainTopology(),
                                           config.seq_size_per_block,
                                           cache_store,
                                           /*cache_model_id=*/0,
                                           /*cp_rank=*/0,
                                           /*cp_size=*/1,
                                           nullptr));

    ASSERT_EQ(cache_store->records.size(), 2u);
    const auto first_key  = "kv_" + makeCacheKey(/*model_id=*/0, "100", /*layer_id=*/0, "default");
    const auto second_key = "kv_" + makeCacheKey(/*model_id=*/0, "200", /*layer_id=*/0, "default");
    EXPECT_NE(cache_store->records[0].blocks.find(first_key), cache_store->records[0].blocks.end());
    EXPECT_NE(cache_store->records[1].blocks.find(second_key), cache_store->records[1].blocks.end());
}

#if USING_CUDA
TEST_F(ExecOpsTest, testSampleFromProbsHandlesSingleAndMultiBlockVocab) {
    auto forced_probs  = torch::eye(4, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    auto forced_output = execSampleFromProbs(forced_probs);
    EXPECT_TRUE(torch::equal(forced_output.cpu(), torch::arange(4, torch::kInt32)));

    auto multi_block_probs     = torch::zeros({2, 2051}, forced_probs.options());
    multi_block_probs[0][2048] = 1.0f;
    multi_block_probs[1][1024] = 1.0f;
    auto multi_block_output    = execSampleFromProbs(multi_block_probs);
    EXPECT_TRUE(torch::equal(multi_block_output.cpu(), torch::tensor({2048, 1024}, torch::kInt32)));
}

TEST_F(ExecOpsTest, testSampleFromProbsUsesDefaultGenerator) {
    auto probabilities =
        torch::full({64, 16}, 1.0f / 16.0f, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    auto generator = at::cuda::detail::getDefaultCUDAGenerator();
    generator.set_current_seed(17);
    auto first = execSampleFromProbs(probabilities);
    generator.set_current_seed(17);
    auto second = execSampleFromProbs(probabilities);
    EXPECT_TRUE(torch::equal(first, second));
}

TEST_F(ExecOpsTest, testSampleFromProbsMatchesDistribution) {
    constexpr int64_t distribution_rows = 2048;
    auto              generator         = at::cuda::detail::getDefaultCUDAGenerator();
    generator.set_current_seed(23);
    auto distribution_probs = torch::softmax(torch::tensor({1.0f, 0.0f, -1.0f}, torch::kFloat32), -1)
                                  .repeat({distribution_rows, 1})
                                  .to(torch::kCUDA);
    auto distribution_output = execSampleFromProbs(distribution_probs);
    auto frequencies         = torch::bincount(distribution_output.to(torch::kLong), {}, 3).to(torch::kFloat32)
                       / static_cast<float>(distribution_rows);
    auto expected_frequencies = torch::softmax(torch::tensor({1.0f, 0.0f, -1.0f}), -1);
    EXPECT_TRUE(torch::allclose(frequencies.cpu(), expected_frequencies, 0.05, 0.02)) << frequencies.cpu();
}
#endif
