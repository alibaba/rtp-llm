#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm/test/KVCMMockTestBase.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <unistd.h>

#include "rtp_llm/cpp/cache/DeviceBlockPoolConfigHelper.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/LinearGroupSet.h"
#include "rtp_llm/cpp/cache/events/KVCacheEventPublisher.h"
#include "rtp_llm/cpp/cache/events/KVCacheEventReporter.h"
#include "rtp_llm/cpp/cache/test/BlockPoolTestHelper.h"
#include "rtp_llm/cpp/utils/AsyncProfilingScope.h"
#include "rtp_llm/cpp/utils/AsyncProfileTrace.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BoundedThreadTestUtils.h"

namespace rtp_llm {
namespace {

class ControlOnlyReporter final: public KVCacheEventReporter {
public:
    std::atomic<bool> enabled{false};

    bool post(const std::string& route, const std::string& body, std::string& response) noexcept override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            requests_.emplace_back(route, body);
        }
        response = std::string(R"({"header":{"status":{"code":"OK"}},"snapshot_required":true,
            "extra_info":"{\"rtp_remote_cache_enabled\":)")
                   + (enabled.load() ? "true" : "false") + R"(}"})";
        cv_.notify_all();
        return true;
    }

    bool waitFor(const std::string& text) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(10), [&] {
            return std::any_of(requests_.begin(), requests_.end(), [&](const auto& request) {
                return request.first == text || request.second.find(text) != std::string::npos;
            });
        });
    }

    std::vector<std::pair<std::string, std::string>> requests() {
        std::lock_guard<std::mutex> lock(mutex_);
        return requests_;
    }

private:
    std::mutex                                       mutex_;
    std::condition_variable                          cv_;
    std::vector<std::pair<std::string, std::string>> requests_;
};

TEST(KVCMLocalTest, ManagerKeepsRemoteControlIndependentOfHbmPublicationSettings) {
    for (int mode = 0; mode < 8; ++mode) {
        SCOPED_TRACE(mode);
        auto        environment = makeBackendEnvironment("kvcm_control_only_" + std::to_string(mode));
        auto        client      = std::make_shared<MockClientWrapper>();
        std::string expected_registration;
        EXPECT_CALL(*client, initForPools(_, _, _, _)).WillOnce(Invoke([&](const auto& configs, auto, auto&, auto&) {
            expected_registration = configs.at("")->registerInstanceRequest();
            return true;
        }));
        EXPECT_CALL(*client, shutdown()).Times(1);
        KVCacheConfig config;
        config.enable_remote_cache                 = true;
        config.kvcm_server_address                 = "outer-rpc";
        config.kv_cache_event_host_ip_port         = "127.0.0.1:19999";
        config.kv_cache_event_snapshot_interval_ms = mode == 4 ? 0 : 600000;
        config.kv_cache_event_publisher_type       = mode == 0 ? "none" : (mode == 6 ? "unknown" : "kvcm");
        config.reuse_cache                         = mode != 1;
        config.enable_device_cache                 = mode != 2;
        if (mode != 0 && mode != 3) {
            config.kv_cache_event_instance_id = "hbm-event-instance";
        }
        RuntimeConfig runtime;
        runtime.model_name = "control_fixture";
        if (mode == 3) {
            auto infos = std::make_shared<kvcm::KVCMConfig::LocationSpecInfoMap>();
            infos->emplace("tp0_Fdefault", environment.cache_config.blockSizeBytesForGroup("default"));
            auto groups = std::make_shared<kvcm::KVCMConfig::LocationSpecGroups>();
            groups->emplace("Fdefault", std::vector<std::string>{"tp0_Fdefault"});
            auto custom = std::make_shared<kvcm::KVCMConfig>(
                false,
                "",
                8,
                "custom-group",
                "custom-remote",
                std::vector<std::string>{"rpc-a", "rpc-b"},
                infos,
                std::make_shared<kvcm::MetaChannelConfig>(),
                std::make_shared<kvcm::SdkWrapperConfig>(),
                groups,
                kvcm::ModelDeployment(runtime.model_name, "fp16", false, 1, 1, 1, "extra", "user-data"));
            config.kvcm_client_config = autil::legacy::ToJsonString(kvcm::ClientWrapper::ConfigMap{{"alias", custom}});
        }
        auto backend = std::make_shared<KVCMStorageBackend>(environment.cache_config,
                                                            config,
                                                            runtime,
                                                            singleRankConfig(),
                                                            SpeculativeExecutionConfig{},
                                                            nullptr,
                                                            false,
                                                            nullptr,
                                                            client);
        auto manager_config = environment.cache_config;
        if (mode == 5) {
            auto groups                               = manager_config.topology().groups();
            groups.front().policy.enable_prefix_reuse = false;
            auto layers                               = manager_config.topology().layers();
            manager_config.setTopology(std::move(groups), std::move(layers));
        }
        KVCacheManager manager(manager_config, false, nullptr, config, singleRankConfig(), runtime);
        auto           full =
            std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{environment.device_pool}, nullptr, nullptr);
        full->initialize(0, manager_config.topologyPtr(), {"default"}, {}, 0);
        manager.block_tree_cache_                   = block_tree_cache_test::makeBlockTreeCacheForTest({full});
        manager.block_tree_cache_->storage_backend_ = backend;
        backend->setReclaimer(manager.block_tree_cache_->reclaimer_);
        ASSERT_FALSE(backend->controlConfig().has_value());
        ASSERT_TRUE(initSingleRank(*backend, environment));
        ASSERT_TRUE(backend->controlConfig().has_value());
        const auto control = *backend->controlConfig();
        EXPECT_EQ(control.register_instance_request, expected_registration);
        if (mode == 3) {
            EXPECT_EQ(control.instance_group, "custom-group");
            EXPECT_EQ(control.instance_id, "custom-remote");
            EXPECT_EQ(control.addresses, (std::vector<std::string>{"rpc-a", "rpc-b"}));
        }
        auto reporter = std::make_shared<ControlOnlyReporter>();
        manager.initCacheEventPublisher(reporter);
        ASSERT_NE(manager.cache_event_publisher_, nullptr);
        ASSERT_TRUE(reporter->waitFor("EVENT_NODE_REGISTER"));
        const auto waitForRemoteState = [&](bool expected) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (std::chrono::steady_clock::now() < deadline) {
                if (backend->remoteCacheEnabled() == expected) {
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return false;
        };
        ASSERT_TRUE(waitForRemoteState(false));
        EXPECT_EQ(manager.block_tree_cache_->tree()->event_publisher_ != nullptr, mode == 7);
        reporter->enabled.store(true);
        ASSERT_TRUE(waitForRemoteState(true));
        ASSERT_TRUE(reporter->waitFor("EVENT_HEARTBEAT"));
        EXPECT_EQ(manager.cache_event_publisher_->tryPublish({KVCacheEventType::BLOCK_ADD, 42, 0}),
                  mode == 7 ? PublishResult::ACCEPTED : PublishResult::DISABLED);
        if (mode == 7) {
            ASSERT_TRUE(reporter->waitFor("EVENT_BLOCK_SNAPSHOT"));
            ASSERT_TRUE(reporter->waitFor("EVENT_BLOCK_ADD"));
        }
        manager.stopCacheEventPublisher();
        const auto requests = reporter->requests();
        ASSERT_FALSE(requests.empty());
        EXPECT_NE(requests.back().second.find("EVENT_HOST_DOWN"), std::string::npos);
        size_t registration_count = 0;
        for (const auto& request : requests) {
            if (mode != 7) {
                EXPECT_EQ(request.second.find("EVENT_BLOCK_"), std::string::npos);
            }
            if (request.first == "/api/registerInstance") {
                ++registration_count;
                autil::legacy::json::JsonMap actual;
                autil::legacy::FromJsonString(actual, request.second);
                if (mode == 7) {
                    EXPECT_EQ(autil::legacy::AnyCast<std::string>(actual.at("instance_id")), "hbm-event-instance");
                    continue;
                }
                EXPECT_EQ(actual.erase("trace_id"), 1u);
                autil::legacy::json::JsonMap expected;
                autil::legacy::FromJsonString(expected, expected_registration);
                EXPECT_EQ(autil::legacy::ToJsonString(actual), autil::legacy::ToJsonString(expected));
            }
        }
        EXPECT_EQ(registration_count, 1u);
    }
}

TEST(KVCMLocalTest, Dsv41PublisherUsesEffectiveBackendFullSpecMerge) {
    for (const std::string model_name : {"DeepSeekV41", "DeepSeekV41DSpark"}) {
        for (const bool tair_backend : {false, true}) {
            SCOPED_TRACE(model_name);
            SCOPED_TRACE(tair_backend);
            std::vector<std::string> tags{"hca_kv", "csa_kv", "indexer_kv"};
            BackendEnvironment       environment;
            environment.cache_config.dtype              = DataType::TYPE_FP16;
            environment.cache_config.layer_num          = tags.size();
            environment.cache_config.seq_size_per_block = 8;
            std::vector<KVCacheSpecPtr>   specs;
            std::vector<std::vector<int>> layers;
            for (size_t index = 0; index < tags.size(); ++index) {
                specs.push_back(test::makeMhaSpec(tags[index], 8, DataType::TYPE_FP16, 1, 2));
                layers.push_back({static_cast<int>(index)});
            }
            environment.cache_config.fromGroupedSpecs(
                specs, layers, std::vector<CacheGroupType>(tags.size(), CacheGroupType::FULL), tags);
            environment.cache_config.finalizeBlockNums(8, RuntimeConfig{});
            initializeEnvironmentPools(environment, "kvcm_three_full_control", 8);

            auto                                  client = std::make_shared<MockClientWrapper>();
            kvcm::KVCMConfig::LocationSpecInfoMap actual_payload_specs;
            EXPECT_CALL(*client, initForPools(_, _, _, _))
                .WillOnce(Invoke([&](const auto& configs, auto, auto&, auto&) {
                    const auto fields =
                        autil::legacy::AnyCast<autil::legacy::json::JsonMap>(autil::legacy::ToJson(configs.at("")));
                    autil::legacy::FromJson(actual_payload_specs, fields.at("location_spec_infos"));
                    return true;
                }));
            EXPECT_CALL(*client, shutdown()).Times(1);
            KVCacheConfig config;
            config.enable_remote_cache                 = true;
            config.kvcm_server_address                 = "outer-rpc";
            config.kvcm_model_sdk_config               = tair_backend ? R"([{"type":"pace"}])" : R"([{"type":"file"}])";
            config.reuse_cache                         = true;
            config.enable_device_cache                 = true;
            config.kv_cache_event_publisher_type       = "kvcm";
            config.kv_cache_event_instance_id          = "hbm-event-instance";
            config.kv_cache_event_host_ip_port         = "127.0.0.1:19999";
            config.kv_cache_event_snapshot_interval_ms = 600000;
            RuntimeConfig runtime;
            runtime.model_name = model_name;
            auto backend       = std::make_shared<KVCMStorageBackend>(environment.cache_config,
                                                                config,
                                                                runtime,
                                                                singleRankConfig(),
                                                                SpeculativeExecutionConfig{},
                                                                nullptr,
                                                                false,
                                                                nullptr,
                                                                client);
            KVCacheManager manager(environment.cache_config, false, nullptr, config, singleRankConfig(), runtime);
            std::vector<DeviceBlockPoolPtr> pools;
            for (const auto& tag : tags) {
                pools.push_back(environment.pools_by_tag.at(tag));
            }
            auto full = std::make_shared<FullGroupSet>(std::move(pools), nullptr, nullptr);
            full->initialize(0, environment.cache_config.topologyPtr(), tags, {}, 0);
            manager.block_tree_cache_                   = block_tree_cache_test::makeBlockTreeCacheForTest({full});
            manager.block_tree_cache_->storage_backend_ = backend;
            backend->setReclaimer(manager.block_tree_cache_->reclaimer_);
            ASSERT_TRUE(initSingleRank(*backend, environment));
            ASSERT_TRUE(backend->controlConfig().has_value());
            EXPECT_EQ(backend->controlConfig()->merge_full_specs, tair_backend);
            std::set<std::string> payload_names;
            for (const auto& [name, bytes] : actual_payload_specs) {
                EXPECT_GT(bytes, 0);
                payload_names.insert(name);
            }
            std::set<std::string> expected_payload{"F0_TP0", "F1_TP0", "F2_TP0"};
            EXPECT_EQ(payload_names, tair_backend ? std::set<std::string>{"F_TP0"} : expected_payload);
            auto reporter = std::make_shared<ControlOnlyReporter>();
            reporter->enabled.store(true);
            manager.initCacheEventPublisher(reporter);
            ASSERT_NE(manager.cache_event_publisher_, nullptr);
            ASSERT_TRUE(reporter->waitFor("EVENT_NODE_REGISTER"));
            EXPECT_EQ(manager.block_tree_cache_->tree()->publication_groups_.size(), tair_backend ? 1 : tags.size());
            manager.stopCacheEventPublisher();
            std::set<std::string> event_names;
            for (const auto& [route, body] : reporter->requests()) {
                if (route != "/api/registerInstance") {
                    continue;
                }
                autil::legacy::json::JsonMap registration;
                autil::legacy::FromJsonString(registration, body);
                const auto infos =
                    autil::legacy::AnyCast<autil::legacy::json::JsonArray>(registration.at("location_spec_infos"));
                for (const auto& info : infos) {
                    const auto fields = autil::legacy::AnyCast<autil::legacy::json::JsonMap>(info);
                    event_names.insert(autil::legacy::AnyCast<std::string>(fields.at("name")));
                }
            }
            std::set<std::string> expected_events{"F0", "F1", "F2"};
            EXPECT_EQ(event_names, tair_backend ? std::set<std::string>{"F"} : expected_events);
        }
    }
}

kvcm::KVCMConfigPtr makeLocalConfig() {
    auto location_infos  = std::make_shared<kvcm::KVCMConfig::LocationSpecInfoMap>();
    auto location_groups = std::make_shared<kvcm::KVCMConfig::LocationSpecGroups>();
    auto channel         = std::make_shared<kvcm::MetaChannelConfig>(/*retry_time=*/1,
                                                             /*connection_timeout=*/1000,
                                                             /*call_timeout=*/100);
    auto sdk             = std::make_shared<kvcm::SdkWrapperConfig>();
    return std::make_shared<kvcm::KVCMConfig>(/*enable_vipserver=*/false,
                                              /*vipserver_domain=*/"",
                                              /*block_size=*/8,
                                              "instance_group",
                                              "instance_id",
                                              std::vector<std::string>{"direct"},
                                              location_infos,
                                              channel,
                                              sdk,
                                              location_groups,
                                              kvcm::ModelDeployment());
}

TEST(KVCMLocalTest, DirectClientRoutesMetadataAndPayload) {
    auto  factory           = std::make_unique<kvcm::MockClientFactory>();
    auto* factory_ptr       = factory.get();
    auto  subscriber        = std::make_unique<kvcm::MockSubscriber>();
    auto* subscriber_ptr    = subscriber.get();
    auto  meta_client       = std::make_unique<kv_cache_manager::MockMetaClient>();
    auto* meta_ptr          = meta_client.get();
    auto  destruction_count = std::make_shared<int>(0);
    auto  transfer_client   = std::make_unique<kv_cache_manager::MockTransferClient>(destruction_count);
    auto* transfer_ptr      = transfer_client.get();

    EXPECT_CALL(*factory_ptr, createSubscriber(false)).WillOnce(Invoke([&subscriber](bool) {
        return std::move(subscriber);
    }));
    EXPECT_CALL(*subscriber_ptr, init(std::vector<std::string>{"direct"})).WillOnce(Return(true));
    EXPECT_CALL(*subscriber_ptr, getAddresses(_)).Times(0);
    EXPECT_CALL(*factory_ptr, createMetaClient(_, _)).WillOnce(Invoke([&meta_client](const auto&, const auto&) {
        return std::move(meta_client);
    }));
    static const std::string storage_config = R"({"sdk_backend_configs":[]})";
    EXPECT_CALL(*meta_ptr, GetStorageConfig()).WillOnce(::testing::ReturnRef(storage_config));
    EXPECT_CALL(*factory_ptr, createTransferClient(_, _)).WillOnce(Invoke([&transfer_client](const auto&, const auto&) {
        return std::move(transfer_client);
    }));

    kvcm::ClientWrapper          wrapper(std::move(factory));
    std::array<char, 64>         registration{};
    kv_cache_manager::RegistSpan span{registration.data(), registration.size()};
    ASSERT_TRUE(
        wrapper.init({{"", makeLocalConfig()}}, {kv_cache_manager::RoleType::HYBRID, &span, "tp0_Ffull"}, "default"));

    const std::vector<int64_t> keys{1, 2};
    kv_cache_manager::Location location;
    location.emplace_back(kv_cache_manager::LocationSpecUnit{"tp0_Ffull", "uri"});
    kv_cache_manager::Locations expected_locations{std::move(location)};
    EXPECT_CALL(*meta_ptr, MatchLocation("match", kv_cache_manager::QueryType::QT_PREFIX_MATCH, keys, _, _, _, _))
        .WillOnce(Return(std::make_pair(kv_cache_manager::ClientErrorCode::ER_OK, expected_locations)));
    const auto [match_ok, locations] = wrapper.match(
        "", "match", kv_cache_manager::QueryType::QT_PREFIX_MATCH, keys, kv_cache_manager::BlockMaskOffset{0}, {});
    EXPECT_TRUE(match_ok);
    EXPECT_EQ(locations.size(), expected_locations.size());

    kv_cache_manager::UriStrVec    uris{"uri"};
    kv_cache_manager::BlockBuffers buffers;
    EXPECT_CALL(*transfer_ptr, LoadKvCaches(uris, _, _)).WillOnce(Return(kv_cache_manager::ClientErrorCode::ER_OK));
    EXPECT_TRUE(wrapper.loadKvCachesForTag("default", uris, buffers));

    kv_cache_manager::WriteLocation write_location;
    write_location.write_session_id = "session";
    EXPECT_CALL(*meta_ptr, StartWrite("start", keys, std::vector<int64_t>{}, std::vector<std::string>{"Ffull"}, 9, 0))
        .WillOnce(Return(std::make_pair(kv_cache_manager::ClientErrorCode::ER_OK, write_location)));
    const auto [start_ok, actual_write_location] =
        wrapper.getWriteLocation("", "start", keys, {}, {"Ffull"}, /*write_timeout_seconds=*/9);
    EXPECT_TRUE(start_ok);
    EXPECT_EQ(actual_write_location.write_session_id, "session");

    EXPECT_CALL(*transfer_ptr, SaveKvCaches(uris, _, _))
        .WillOnce(Return(
            std::make_pair(kv_cache_manager::ClientErrorCode::ER_OK, kv_cache_manager::UriStrVec{"actual_uri"})));
    const auto [save_ok, actual_uris] = wrapper.saveKvCachesForTag("default", uris, buffers);
    EXPECT_TRUE(save_ok);
    EXPECT_EQ(actual_uris, (kv_cache_manager::UriStrVec{"actual_uri"}));

    const kv_cache_manager::UriStrVec failed_uris{"failed_uri"};
    EXPECT_CALL(*transfer_ptr, SaveKvCaches(failed_uris, _, _))
        .WillOnce(Return(std::make_pair(kv_cache_manager::ClientErrorCode::ER_SDK_TIMEOUT,
                                        kv_cache_manager::UriStrVec{"partial_uri"})));
    const auto [failed_save_ok, failed_actual_uris] = wrapper.saveKvCachesForTag("default", failed_uris, buffers);
    EXPECT_FALSE(failed_save_ok);
    EXPECT_TRUE(failed_actual_uris.empty());

    EXPECT_CALL(*meta_ptr,
                FinishWrite("finish",
                            "session",
                            ::testing::VariantWith<kv_cache_manager::BlockMaskOffset>(::testing::Eq(0u)),
                            ::testing::IsEmpty()))
        .WillOnce(Return(kv_cache_manager::ClientErrorCode::ER_OK));
    EXPECT_TRUE(wrapper.finishWrite("", "finish", "session", kv_cache_manager::BlockMaskOffset{0}, {}));
    wrapper.shutdown();
    EXPECT_EQ(*destruction_count, 1);
}

TEST(KVCMLocalTest, InitRejectsMissingTopologyAndInvalidPoolShape) {
    auto environment    = makeBackendEnvironment("kvcm_storage_backend_invalid_init_shape");
    auto client_wrapper = std::make_shared<MockClientWrapper>();
    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _)).Times(0);
    EXPECT_CALL(*client_wrapper, shutdown()).Times(0);
    auto backend  = makeBackend(environment, singleRankConfig(), client_wrapper);
    auto resolver = [&](int layer_id, const std::string&, int block_id) {
        return environment.device_pool->convertIndexToBuffer(layer_id, block_id);
    };

    EXPECT_ANY_THROW(backend->init(nullptr, {}, resolver));
    EXPECT_ANY_THROW(backend->init(environment.cache_config.topologyPtr(), {}, resolver));
    EXPECT_ANY_THROW(backend->init(environment.cache_config.topologyPtr(), {{"default", nullptr}}, resolver));
}

TEST(KVCMLocalTest, GdrRegistrationUsesActualAllocationSpan) {
    auto environment    = makeBackendEnvironment("kvcm_storage_backend_gdr_span");
    auto client_wrapper = std::make_shared<MockClientWrapper>();

    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _))
        .WillOnce(Invoke([&](const kvcm::ClientWrapper::ConfigMap&,
                             kv_cache_manager::RoleType,
                             const std::vector<kvcm::ClientWrapper::PoolRegistration>& registrations,
                             const std::vector<std::string>&) {
            if (registrations.size() != 1u) {
                ADD_FAILURE() << "expected one GDR pool registration";
                return false;
            }
            const auto& registration = registrations.front();
            EXPECT_EQ(registration.span.base, environment.device_pool->getBaseAddress());
            EXPECT_EQ(registration.span.size, environment.device_pool->getAllocationSizeBytes());
            const long page_size = sysconf(_SC_PAGESIZE);
            EXPECT_GT(page_size, 0);
            if (page_size <= 0) {
                return false;
            }
            EXPECT_EQ(reinterpret_cast<uintptr_t>(registration.span.base) % static_cast<size_t>(page_size), 0u);
            EXPECT_EQ(registration.span.size % static_cast<size_t>(page_size), 0u);
            EXPECT_TRUE(registration.memory_registrations.has_value());
            if (!registration.memory_registrations.has_value()) {
                return false;
            }
            EXPECT_EQ(registration.memory_registrations->gpu.size(), 1u);
            if (registration.memory_registrations->gpu.size() != 1u) {
                return false;
            }
            EXPECT_EQ(registration.memory_registrations->gpu.front().size,
                      environment.device_pool->getAllocationSizeBytes());
            return true;
        }));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    auto backend = makeBackend(environment,
                               singleRankConfig(),
                               client_wrapper,
                               /*broadcast_manager=*/nullptr,
                               /*metrics_reporter=*/nullptr,
                               /*gdr_enabled=*/true);
    ASSERT_TRUE(initSingleRank(*backend.backend, environment));
}

TEST(KVCMLocalTest, GdrFallsBackToStandardRegistrationForHostPinnedPool) {
    auto environment = makeHybridBackendEnvironment("kvcm_storage_backend_mixed_gdr_span");
    ASSERT_EQ(environment.cache_config.groupTags().size(), 2u);

    const auto& host_tag = environment.cache_config.groupTags().back();
    ASSERT_NE(host_tag, environment.cache_config.groupTags().front());
    auto old_pool = environment.pools_by_tag.at(host_tag);
    old_pool->decRef(environment.block_id);

    auto host_config       = std::make_shared<DeviceBlockPoolConfig>(DeviceBlockPoolConfigHelper::createConfigForGroup(
        environment.cache_config, environment.cache_config.topology().group(host_tag)));
    host_config->pool_name = "mixed_gdr_host_pinned";
    host_config->use_pinned_cpu_backing    = true;
    host_config->use_device_malloc_backing = false;
    auto host_pool                         = std::make_shared<DeviceBlockPool>(host_config);
    ASSERT_TRUE(host_pool->init());
    const auto host_block = host_pool->malloc();
    ASSERT_TRUE(host_block.has_value());
    ASSERT_EQ(*host_block, environment.block_id);
    host_pool->incRef(*host_block);
    environment.pools_by_tag[host_tag] = host_pool;

    auto client_wrapper = std::make_shared<MockClientWrapper>();
    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _))
        .WillOnce(Invoke([&](const kvcm::ClientWrapper::ConfigMap&,
                             kv_cache_manager::RoleType,
                             const std::vector<kvcm::ClientWrapper::PoolRegistration>& registrations,
                             const std::vector<std::string>&                           tags) {
            EXPECT_EQ(registrations.size(), environment.cache_config.groupTags().size());
            EXPECT_EQ(tags.size(), registrations.size());
            if (registrations.size() != tags.size()) {
                return false;
            }
            for (size_t index = 0; index < tags.size(); ++index) {
                const auto& pool         = environment.pools_by_tag.at(tags[index]);
                const auto& registration = registrations[index];
                EXPECT_EQ(registration.span.base, pool->getBaseAddress());
                if (tags[index] == host_tag) {
                    EXPECT_EQ(pool->where(), MemoryType::MEMORY_CPU_PINNED);
                    EXPECT_EQ(registration.span.size, pool->getTotalSizeBytes());
                    EXPECT_FALSE(registration.memory_registrations.has_value());
                } else {
                    EXPECT_TRUE(pool->usesDedicatedDeviceAllocation());
                    EXPECT_EQ(registration.span.size, pool->getAllocationSizeBytes());
                    if (!registration.memory_registrations.has_value()) {
                        ADD_FAILURE() << "expected GDR memory registration for device pool";
                        return false;
                    }
                    if (registration.memory_registrations->gpu.size() != 1u) {
                        ADD_FAILURE() << "expected one GPU registration for device pool";
                        return false;
                    }
                    EXPECT_EQ(registration.memory_registrations->gpu.front().base, pool->getBaseAddress());
                    EXPECT_EQ(registration.memory_registrations->gpu.front().size, pool->getAllocationSizeBytes());
                }
            }
            return true;
        }));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    auto backend = makeBackend(environment,
                               singleRankConfig(),
                               client_wrapper,
                               /*broadcast_manager=*/nullptr,
                               /*metrics_reporter=*/nullptr,
                               /*gdr_enabled=*/true);
    ASSERT_TRUE(initSingleRank(*backend.backend, environment));
}

TEST(KVCMLocalTest, LegacyEmptyRemoteResponsePreservesOneofPresence) {
    FunctionResponsePB response;
    response.mutable_remote_response();
    std::string serialized;
    ASSERT_TRUE(response.SerializeToString(&serialized));

    FunctionResponsePB parsed;
    ASSERT_TRUE(parsed.ParseFromString(serialized));
    ASSERT_TRUE(parsed.has_remote_response());
    EXPECT_EQ(parsed.remote_response().transfer_status(), REMOTE_TRANSFER_STATUS_UNSPECIFIED);
}

TEST(KVCMLocalTest, ExecuteFunctionPropagatesMetadataErrorsAndPreservesTransferStatus) {
    rtp_llm::initLogger();
    createDevice();
    auto environment    = makeBackendEnvironment("kvcm_rpc_result");
    auto client_wrapper = std::make_shared<MockClientWrapper>();
    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _)).WillOnce(Return(true));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    auto backend = makeBackend(environment, singleRankConfig(), client_wrapper);
    ASSERT_TRUE(initSingleRank(*backend.backend, environment));

    KVCacheManager manager(environment.cache_config);
    ASSERT_TRUE(manager.init());
    manager.blockTreeCache()->storage_backend_ = std::move(backend.backend);

    for (const auto operation : {REMOTE_OPERATION_REMOVE_CACHE,
                                 REMOTE_OPERATION_GET_LOCATIONS_BY_BACKEND,
                                 REMOTE_OPERATION_GET_HOST_CACHE_STATE}) {
        FunctionRequestPB request;
        request.mutable_remote_request()->set_op(operation);
        request.mutable_remote_request()->mutable_metadata()->set_query_type(999);
        FunctionResponsePB response;
        EXPECT_FALSE(manager.executeFunction(request, response));
    }

    for (const auto ec :
         {kv_cache_manager::ClientErrorCode::ER_CLIENT_NOT_EXISTS, kv_cache_manager::ClientErrorCode::ER_SDK_TIMEOUT}) {
        client_wrapper->load_status = ec;
        client_wrapper->save_status = ec;
        for (const auto operation : {REMOTE_OPERATION_READ, REMOTE_OPERATION_WRITE}) {
            FunctionRequestPB request;
            auto*             remote = request.mutable_remote_request();
            remote->set_op(operation);
            identifyReadRequest(*remote);
            remote->add_group_tags("default");
            remote->add_block_ids(environment.block_id);
            remote->add_uris("transfer_uri");
            FunctionResponsePB response;
            EXPECT_TRUE(manager.executeFunction(request, response));
            ASSERT_TRUE(response.has_remote_response());
            EXPECT_EQ(response.remote_response().transfer_status(),
                      ec == kv_cache_manager::ClientErrorCode::ER_SDK_TIMEOUT ? REMOTE_TRANSFER_STATUS_TIMEOUT :
                                                                                REMOTE_TRANSFER_STATUS_FAILED);
        }
    }
}

TEST(KVCMLocalTest, ExternalWritebackPersistsDevicePrefixMissingFromRemote) {
    for (const bool hybrid : {false, true}) {
        SCOPED_TRACE(hybrid);
        auto env = hybrid ? makeHybridBackendEnvironment("external_hybrid") : makeBackendEnvironment("external_full");
        auto client = std::make_shared<MockClientWrapper>();
        EXPECT_CALL(*client, initForPools(_, _, _, _)).WillOnce(Return(true));
        EXPECT_CALL(*client, shutdown()).Times(1);
        KVCacheConfig kv_config;
        kv_config.kvcm_server_address = "unused-test-address";
        RuntimeConfig runtime;
        runtime.model_name = "kvcm_test_model";
        auto backend       = std::make_shared<KVCMStorageBackend>(env.cache_config,
                                                            kv_config,
                                                            runtime,
                                                            singleRankConfig(),
                                                            SpeculativeExecutionConfig{},
                                                            nullptr,
                                                            /*gdr_enabled=*/false,
                                                            nullptr,
                                                            client);

        ScopedReferencedBlocks          blocks(env, 2);
        std::vector<GroupSetPtr>        groups;
        std::vector<GroupSetResource>   prefix, suffix;
        kv_cache_manager::WriteLocation location;
        location.write_session_id = "external";
        location.block_mask       = kv_cache_manager::BlockMaskOffset{0};
        location.locations.resize(2);
        for (const auto& tag : env.cache_config.groupTags()) {
            const bool linear = env.cache_config.topology().group(tag).policy.group_type == CacheGroupType::LINEAR;
            std::vector<DeviceBlockPoolPtr> pools{env.pools_by_tag.at(tag)};
            GroupSetPtr                     group;
            if (linear) {
                group = std::make_shared<LinearGroupSet>(pools, nullptr, nullptr);
            } else {
                group = std::make_shared<FullGroupSet>(pools, nullptr, nullptr);
            }
            group->initialize(groups.size(), env.cache_config.topologyPtr(), {tag}, {}, 0);
            groups.push_back(group);
            prefix.emplace_back().device_blocks = {blocks.get()[0]};
            suffix.emplace_back().device_blocks = {blocks.get()[1]};
            const auto                  spec    = (linear ? "tp0_L" : "tp0_F") + tag;
            kv_cache_manager::UriStrVec uris{tag + "_prefix", tag + "_suffix"};
            for (size_t i = 0; i < uris.size(); ++i) {
                location.locations[i].push_back({spec, uris[i]});
            }
            auto check_buffers = [&env, &blocks, tag](const kv_cache_manager::BlockBuffers& buffers) {
                ASSERT_EQ(buffers.size(), blocks.get().size());
                for (size_t i = 0; i < buffers.size(); ++i) {
                    const auto& iovs  = buffers[i].iovs;
                    size_t      index = 0;
                    for (const auto layer : env.cache_config.layerIdsForGroup(tag)) {
                        for (const auto& part : environmentBuffers(env, layer, tag, blocks.get()[i])) {
                            ASSERT_LT(index, iovs.size());
                            EXPECT_EQ(iovs[index].base, part.addr);
                            EXPECT_EQ(iovs[index].size, part.size_bytes);
                            ++index;
                        }
                    }
                    EXPECT_EQ(index, iovs.size());
                }
            };
            EXPECT_CALL(*client, saveKvCachesForTag(tag, uris, _, _))
                .WillOnce(::testing::DoAll(::testing::WithArg<2>(check_buffers), Return(std::make_pair(true, uris))));
        }
        // KVCM infers a single FULL group. Hybrid requests specify the groups for each key.
        const auto expected_groups =
            hybrid ? std::vector<std::string>{"Ffull1Llinear", "Ffull1Llinear"} : std::vector<std::string>{};
        EXPECT_CALL(*client, getWriteLocation(_, _, CacheKeysType({101, 102}), _, expected_groups, _, 0))
            .WillOnce(Return(std::make_pair(true, location)));
        EXPECT_CALL(*client, abortWrite(_, _, _)).Times(0);
        EXPECT_CALL(
            *client,
            finishWrite(
                _, _, "external", ::testing::VariantWith<kv_cache_manager::BlockMaskOffset>(::testing::Eq(2u)), _))
            .WillOnce(Return(true));
        BlockTreeCacheConfig config;
        config.enable_device_cache = true;
        config.enable_remote_cache = true;
        auto cache                 = block_tree_cache_test::makeBlockTreeCacheForTest(groups, config, backend);
        ASSERT_NE(cache, nullptr);
        ASSERT_TRUE(block_tree_cache_test::insertGroupSetResources(*cache, {101}, {prefix}));
        std::vector<GroupSetResource> empty_prefix(groups.size());
        ASSERT_TRUE(cache->insertExternalBlocks({101, 102}, 1, {empty_prefix, suffix}, currentTimeMs() + 10000).ok());
        ASSERT_TRUE(waitForBackendOperationsForTest(*backend));
    }
}

TEST(KVCMLocalTest, MatchAndReadUseReturnedLocation) {
    auto environment    = makeBackendEnvironment("kvcm_storage_backend_match_read");
    auto client_wrapper = std::make_shared<MockClientWrapper>();

    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _)).WillOnce(Return(true));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    auto backend = makeBackend(environment, singleRankConfig(), client_wrapper);
    ASSERT_TRUE(initSingleRank(*backend.backend, environment));

    kv_cache_manager::Locations locations{
        kv_cache_manager::Location{kv_cache_manager::LocationSpecUnit{"tp0_Fdefault", "read_uri"}}};
    EXPECT_CALL(*client_wrapper,
                match(_, _, kv_cache_manager::QueryType::QT_PREFIX_MATCH, std::vector<int64_t>{101}, _, _))
        .WillOnce(Return(std::make_pair(true, locations)));
    auto observation = match(*backend.backend, makeStorageRequest(environment));
    ASSERT_TRUE(observation.success);
    ASSERT_EQ(observation.matched_blocks_num, 1u);
    ASSERT_NE(observation.match_meta, nullptr);

    EXPECT_CALL(*client_wrapper, loadKvCachesForTag("default", kv_cache_manager::UriStrVec{"read_uri"}, _, _))
        .WillOnce(Invoke([](const std::string&,
                            const kv_cache_manager::UriStrVec&,
                            kv_cache_manager::BlockBuffers& buffers,
                            const std::shared_ptr<kv_cache_manager::TransferTraceInfo>&) {
            EXPECT_EQ(buffers.size(), 1u);
            return true;
        }));
    EXPECT_TRUE(read(*backend.backend, makeStorageRequest(environment), std::move(observation.match_meta)));
}

TEST(KVCMLocalTest, PositionalReplicaDescriptorBindsActualDeviceTarget) {
    auto environment    = makeBackendEnvironment("kvcm_storage_backend_planned_replica");
    auto client_wrapper = std::make_shared<MockClientWrapper>();
    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _)).WillOnce(Return(true));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    auto backend = makeBackend(environment, singleRankConfig(), client_wrapper);
    ASSERT_TRUE(initSingleRank(*backend.backend, environment));

    const kv_cache_manager::Locations locations{
        kv_cache_manager::Location{kv_cache_manager::LocationSpecUnit{"tp0_Fdefault", "planned_uri"}}};
    EXPECT_CALL(*client_wrapper,
                match(_, _, kv_cache_manager::QueryType::QT_BATCH_GET, std::vector<int64_t>{101}, _, _))
        .WillOnce(Return(std::make_pair(true, locations)));
    auto query = makeStorageRequest(environment);
    query.positional_replicas = true;
    auto observation = match(*backend.backend, std::move(query));
    ASSERT_TRUE(observation.success);
    ASSERT_NE(observation.match_meta, nullptr);
    EXPECT_EQ(observation.matched_blocks_num, 0u);
    EXPECT_TRUE(observation.match_meta->replicaDescriptor(0, {"no_layout_match"}).empty());
    auto descriptor = observation.match_meta->replicaDescriptor(0, {"default"});
    ASSERT_FALSE(descriptor.empty());

    auto actual = makeStorageRequest(environment);
    actual.replica_descriptors = {{std::move(descriptor)}};
    EXPECT_CALL(*client_wrapper,
                loadKvCachesForTag("default", kv_cache_manager::UriStrVec{"planned_uri"}, _, _))
        .WillOnce(Return(true));
    EXPECT_TRUE(read(*backend.backend, std::move(actual), nullptr));
}

TEST(KVCMLocalTest, SuccessfulMatchPreservesLocalPrefixAndReadsOnlyRemoteSuffix) {
    auto environment    = makeBackendEnvironment("kvcm_storage_backend_partial_local_prefix");
    auto client_wrapper = std::make_shared<MockClientWrapper>();

    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _)).WillOnce(Return(true));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    auto backend = makeBackend(environment, singleRankConfig(), client_wrapper);
    ASSERT_TRUE(initSingleRank(*backend.backend, environment));
    ScopedReferencedBlocks source_blocks(environment.device_pool, 3);
    const auto&            block_ids         = source_blocks.get();
    const auto             second_block_info = environment.device_pool->convertIndexToBuffer(0, block_ids[1]);
    const auto             third_block_info  = environment.device_pool->convertIndexToBuffer(0, block_ids[2]);
    ASSERT_EQ(second_block_info.size(), 1u);
    ASSERT_EQ(third_block_info.size(), 1u);

    kv_cache_manager::Locations locations{
        kv_cache_manager::Location{kv_cache_manager::LocationSpecUnit{"tp0_Fdefault", "read_uri_102"}},
        kv_cache_manager::Location{kv_cache_manager::LocationSpecUnit{"tp0_Fdefault", "read_uri_103"}},
    };
    EXPECT_CALL(*client_wrapper,
                match(_, _, kv_cache_manager::QueryType::QT_PREFIX_MATCH, std::vector<int64_t>({101, 102, 103}), _, _))
        .WillOnce(Invoke([locations](const std::string&,
                                     const std::string&,
                                     kv_cache_manager::QueryType,
                                     const std::vector<int64_t>&,
                                     const kv_cache_manager::BlockMask& block_mask,
                                     const kv_cache_manager::ForwardContext&) {
            const auto* offset = std::get_if<kv_cache_manager::BlockMaskOffset>(&block_mask);
            EXPECT_NE(offset, nullptr);
            if (offset != nullptr) {
                EXPECT_EQ(*offset, 1u);
            }
            return std::make_pair(true, locations);
        }));
    auto request =
        makeStorageRequest(environment, /*keys=*/{101, 102, 103}, /*local_matched_blocks=*/1, /*block_ids=*/block_ids);
    auto observation = match(*backend.backend, request);
    ASSERT_TRUE(observation.success);
    ASSERT_EQ(observation.matched_blocks_num, 3u);
    ASSERT_NE(observation.match_meta, nullptr);

    EXPECT_CALL(*client_wrapper,
                loadKvCachesForTag("default", kv_cache_manager::UriStrVec({"read_uri_102", "read_uri_103"}), _, _))
        .WillOnce(Invoke([second_base = second_block_info.front().addr, third_base = third_block_info.front().addr](
                             const std::string&,
                             const kv_cache_manager::UriStrVec&,
                             kv_cache_manager::BlockBuffers& buffers,
                             const std::shared_ptr<kv_cache_manager::TransferTraceInfo>&) {
            if (buffers.size() != 2u || buffers[0].iovs.size() != 1u || buffers[1].iovs.size() != 1u) {
                ADD_FAILURE() << "KVCM read received an invalid block-buffer shape";
                return false;
            }
            EXPECT_EQ(buffers[0].iovs[0].base, second_base);
            EXPECT_EQ(buffers[1].iovs[0].base, third_base);
            return true;
        }));
    EXPECT_TRUE(read(*backend.backend, std::move(request), std::move(observation.match_meta)));
}

TEST(KVCMLocalTest, MatchFailurePreservesLocalPrefix) {
    auto environment    = makeBackendEnvironment("kvcm_storage_backend_match_fallback");
    auto client_wrapper = std::make_shared<MockClientWrapper>();

    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _)).WillOnce(Return(true));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    auto backend = makeBackend(environment, singleRankConfig(), client_wrapper);
    ASSERT_TRUE(initSingleRank(*backend.backend, environment));

    EXPECT_CALL(*client_wrapper,
                match(_, _, kv_cache_manager::QueryType::QT_PREFIX_MATCH, std::vector<int64_t>({101, 102}), _, _))
        .WillOnce(Return(std::make_pair(false, kv_cache_manager::Locations{})));
    auto observation =
        match(*backend.backend, makeStorageRequest(environment, /*keys=*/{101, 102}, /*local_matched_blocks=*/1));
    EXPECT_TRUE(observation.success);
    EXPECT_EQ(observation.matched_blocks_num, 1u);
    EXPECT_EQ(observation.match_meta, nullptr);
}

TEST(KVCMLocalTest, InvalidMatchLocationReportsNoHitAndDoesNotDispatchPayload) {
    auto environment    = makeBackendEnvironment("kvcm_storage_backend_invalid_location");
    auto client_wrapper = std::make_shared<MockClientWrapper>();

    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _)).WillOnce(Return(true));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    auto backend = makeBackend(environment, singleRankConfig(), client_wrapper);
    ASSERT_TRUE(initSingleRank(*backend.backend, environment));

    kv_cache_manager::Locations locations{
        kv_cache_manager::Location{kv_cache_manager::LocationSpecUnit{"unknown_spec", "read_uri"}}};
    EXPECT_CALL(*client_wrapper, match(_, _, _, _, _, _)).WillOnce(Return(std::make_pair(true, locations)));
    auto observation = match(*backend.backend, makeStorageRequest(environment));
    EXPECT_CALL(*client_wrapper, loadKvCachesForTag("default", _, _, _)).Times(0);
    EXPECT_FALSE(observation.success);
    EXPECT_EQ(observation.matched_blocks_num, 0u);
    EXPECT_EQ(observation.match_meta, nullptr);
}

TEST(KVCMLocalTest, TP2PayloadWaitReleasesCoordinatorAndShutdownDrainsSettlement) {
    for (const auto& [write, late] : {std::make_pair(false, false),
                                      std::make_pair(false, true),
                                      std::make_pair(true, false),
                                      std::make_pair(true, true)}) {
        SCOPED_TRACE(::testing::Message() << "write=" << write << ", late=" << late);
        auto environment = std::make_shared<BackendEnvironment>(
            makeBackendEnvironment(write ? "kvcm_tp2_deferred_write" : "kvcm_tp2_deferred_read"));
        auto client = std::make_shared<MockClientWrapper>();
        EXPECT_CALL(*client, initForPools(_, _, _, _)).WillOnce(Return(true));
        EXPECT_CALL(*client, shutdown()).Times(1);
        auto first_state            = std::make_shared<KVCMBroadcastState>();
        auto second_state           = std::make_shared<KVCMBroadcastState>();
        auto entered                = std::make_shared<std::promise<void>>();
        auto release                = std::make_shared<std::promise<void>>();
        auto rank_entered           = entered->get_future();
        auto released               = release->get_future().share();
        second_state->worker_action = [entered, released, first_call = std::make_shared<std::atomic<bool>>(true)] {
            if (first_call->exchange(false)) {
                entered->set_value();
                released.wait();
            }
        };
        KVCMBroadcastRpcServer first(0, first_state), second(1, second_state);
        ASSERT_TRUE(first.start());
        ASSERT_TRUE(second.start());
        auto broadcast =
            std::make_shared<BroadcastManager>(std::vector<std::string>{first.address(), second.address()});
        ASSERT_TRUE(broadcast->init());
        auto parallel    = singleRankConfig();
        parallel.tp_size = 2;
        KVCacheConfig config;
        config.kvcm_asyncwrapper_thread_num = 1;
        config.kvcm_asyncwrapper_queue_size = 0;
        auto backend                        = std::make_shared<BackendHandle>(
            makeBackend(*environment, parallel, client, broadcast, nullptr, false, config));
        block_tree_cache_detail::ScopeRollback unblock([release] { release->set_value(); });
        ASSERT_TRUE(initSingleRank(*backend->backend, *environment));
        auto profile = AsyncProfileSession::start(128);
        ASSERT_TRUE(profile);
        block_tree_cache_detail::ScopeRollback stop_profile([&] { profile->finish(); });
        const kv_cache_manager::Locations      locations{
                 {{"tp0_Fdefault", "pace://read0"}, {"tp1_Fdefault", "pace://read1"}}};
        auto request       = makeStorageRequest(*environment);
        request.request_id = 42;
        if (late)
            request.transfer_task.emplace(std::vector<TransferDescriptor>{}, std::chrono::seconds(2));
        const auto refs       = environment->device_pool->refCount(environment->block_id);
        auto       completed  = std::make_shared<std::promise<void>>();
        auto       result     = completed->get_future();
        auto       progressed = std::make_shared<std::promise<bool>>();
        auto       next       = progressed->get_future();
        if (write) {
            kv_cache_manager::WriteLocation allocation;
            allocation.write_session_id      = "deferred-write";
            allocation.block_mask            = kv_cache_manager::BlockMaskOffset{0};
            allocation.locations             = locations;
            auto next_allocation             = allocation;
            next_allocation.write_session_id = "next-write";
            EXPECT_CALL(*client, getWriteLocation(_, _, _, _, _, _, 0))
                .WillOnce(Return(std::make_pair(true, allocation)))
                .WillOnce(Return(std::make_pair(true, next_allocation)));
            const auto all_written = ::testing::Eq(kv_cache_manager::BlockMask{kv_cache_manager::BlockMaskOffset{1}});
            EXPECT_CALL(*client, finishWrite(_, _, "next-write", all_written, _))
                .WillOnce(::testing::InvokeWithoutArgs([progressed] {
                    progressed->set_value(true);
                    return true;
                }));
            auto acknowledge = ::testing::InvokeWithoutArgs([completed] {
                completed->set_value();
                return true;
            });
            if (late) {
                EXPECT_CALL(*client, finishWrite(_, _, "deferred-write", _, _)).Times(0);
                EXPECT_CALL(*client, abortWrite(_, _, "deferred-write")).WillOnce(acknowledge);
            } else {
                EXPECT_CALL(*client, abortWrite(_, _, _)).Times(0);
                EXPECT_CALL(*client, finishWrite(_, _, "deferred-write", all_written, _)).WillOnce(acknowledge);
            }
            ASSERT_TRUE(backend->backend->write(backend->backend->prepareWrite(request)));
        } else {
            EXPECT_CALL(*client, match(_, _, _, _, _, _)).WillRepeatedly(Return(std::make_pair(true, locations)));
            auto matched = match(*backend->backend, request);
            ASSERT_TRUE(matched.success);
            backend->backend->read(request, matched.match_meta, [completed, expect_late = late](ErrorInfo e) {
                if (expect_late)
                    EXPECT_EQ(e.code(), ErrorCode::DEADLINE_EXCEEDED);
                else
                    EXPECT_TRUE(e.ok());
                completed->set_value();
            });
        }
        ASSERT_EQ(rank_entered.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_EQ(result.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
        EXPECT_EQ(environment->device_pool->refCount(environment->block_id), refs + 1);
        if (write) {
            auto next_request       = makeStorageRequest(*environment, {102});
            next_request.request_id = 43;
            ASSERT_TRUE(backend->backend->write(backend->backend->prepareWrite(std::move(next_request))));
        } else {
            backend->backend->match(request, [progressed](size_t, auto, bool ok) { progressed->set_value(ok); });
        }
        ASSERT_EQ(next.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_TRUE(next.get());
        if (late) {
            auto                                   worker_entered = std::make_shared<std::promise<void>>();
            auto                                   worker         = worker_entered->get_future();
            std::promise<void>                     release_worker;
            auto                                   worker_released = release_worker.get_future().share();
            block_tree_cache_detail::ScopeRollback unblock_worker([&] { release_worker.set_value(); });
            ASSERT_TRUE(backend->backend->executor_->submit(
                [worker_entered, worker_released] {
                    worker_entered->set_value();
                    worker_released.wait();
                },
                BlockTreeTaskClass::LOAD));
            ASSERT_EQ(worker.wait_for(std::chrono::seconds(5)), std::future_status::ready);
            unblock.run();
            const auto deadline = request.transfer_task->deadline();
            // Observe successful RPC completion queued before the deadline, then
            // delay only its settlement. A transport timeout is a different case.
            while (backend->backend->executor_->queueSizes().completion == 0
                   && std::chrono::steady_clock::now() < deadline)
                ASSERT_EQ(result.wait_for(std::chrono::milliseconds(1)), std::future_status::timeout);
            ASSERT_EQ(backend->backend->executor_->queueSizes().completion, 1u);
            ASSERT_EQ(result.wait_until(deadline), std::future_status::timeout);
        }
        block_tree_cache_test::BoundedThread<void> stopping([backend, environment] { backend->backend->shutdown(); });
        if (!late) {
            EXPECT_EQ(stopping.waitFor(std::chrono::milliseconds(50)), std::future_status::timeout);
            EXPECT_EQ(result.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
            unblock.run();
        }
        ASSERT_EQ(stopping.waitFor(std::chrono::seconds(5)), std::future_status::ready);
        stopping.get();
        ASSERT_EQ(result.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        result.get();
        EXPECT_FALSE(environment->device_pool->isFrozen(environment->block_id));
        EXPECT_EQ(environment->device_pool->refCount(environment->block_id), refs);
        const auto events = profile->finish();
        stop_profile.dismiss();
        const std::string io_stage = write ? "write_io" : "read_io";
        const auto        count    = std::count_if(events.begin(), events.end(), [&](const auto& event) {
            return event.record.stage == io_stage && event.record.kind == AsyncProfileKind::Lifecycle;
        });
        EXPECT_EQ(count, write ? 2 : 1);
        const auto trace = mergeAsyncProfileTrace(R"({"traceEvents":[]})", events);
        EXPECT_EQ(trace.find("cache.transfer.storage_backend." + io_stage + "("), std::string::npos);
        for (const auto* stage : {write ? "write_submit" : "read_submit", write ? "write_complete" : "read_complete"}) {
            size_t executions = 0;
            for (const auto& event : events) {
                if (event.record.stage != stage)
                    continue;
                ++executions;
                EXPECT_EQ(event.record.kind, AsyncProfileKind::Execution);
                EXPECT_GT(event.record.start_tid, 0);
                EXPECT_EQ(event.record.start_tid, event.end_tid);
                EXPECT_GE(event.record.request_id, 0);
                EXPECT_NE(trace.find(event.name), std::string::npos);
            }
            EXPECT_EQ(executions, write ? 2u : 1u) << stage;
        }
    }
}

TEST(KVCMLocalTest, TP2DuplicateRankMatchReportsNoHitAndDoesNotDispatchPayload) {
    auto environment    = makeBackendEnvironment("kvcm_storage_backend_tp2_duplicate_rank");
    auto client_wrapper = std::make_shared<MockClientWrapper>();

    ParallelismConfig parallelism_config;
    parallelism_config.tp_size    = 2;
    parallelism_config.tp_rank    = 0;
    parallelism_config.local_rank = 0;

    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _)).WillOnce(Return(true));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    EXPECT_CALL(*client_wrapper, loadKvCachesForTag("default", _, _, _)).Times(0);
    auto broadcast_manager =
        std::make_shared<BroadcastManager>(std::vector<std::string>{"unused-rank-0", "unused-rank-1"});
    auto backend = makeBackend(environment, parallelism_config, client_wrapper, std::move(broadcast_manager));
    ASSERT_TRUE(backend->init(environment.cache_config.topologyPtr(),
                              environment.pools_by_tag,
                              [&](int layer_id, const std::string&, int block_id) {
                                  return environment.device_pool->convertIndexToBuffer(layer_id, block_id);
                              }));

    kv_cache_manager::Locations locations{kv_cache_manager::Location{
        kv_cache_manager::LocationSpecUnit{"tp0_Fdefault", "rank0_uri"},
        kv_cache_manager::LocationSpecUnit{"tp0_Fdefault", "duplicate_rank0_uri"},
    }};
    EXPECT_CALL(*client_wrapper, match(_, _, _, _, _, _)).WillOnce(Return(std::make_pair(true, locations)));
    const auto observation = match(*backend.backend, makeStorageRequest(environment));
    EXPECT_FALSE(observation.success);
    EXPECT_EQ(observation.matched_blocks_num, 0u);
    EXPECT_EQ(observation.match_meta, nullptr);
}

TEST(KVCMLocalTest, PayloadReadFailurePropagatesToCompletion) {
    auto environment    = makeBackendEnvironment("kvcm_storage_backend_read_failure");
    auto client_wrapper = std::make_shared<MockClientWrapper>();

    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _)).WillOnce(Return(true));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    auto backend = makeBackend(environment, singleRankConfig(), client_wrapper);
    ASSERT_TRUE(initSingleRank(*backend.backend, environment));

    kv_cache_manager::Locations locations{
        kv_cache_manager::Location{kv_cache_manager::LocationSpecUnit{"tp0_Fdefault", "read_uri"}}};
    EXPECT_CALL(*client_wrapper, match(_, _, _, _, _, _)).WillOnce(Return(std::make_pair(true, locations)));
    auto observation = match(*backend.backend, makeStorageRequest(environment));
    ASSERT_TRUE(observation.success);
    ASSERT_NE(observation.match_meta, nullptr);

    const auto ref_count_before = environment.device_pool->refCount(environment.block_id);
    EXPECT_CALL(*client_wrapper, loadKvCachesForTag("default", kv_cache_manager::UriStrVec{"read_uri"}, _, _))
        .WillOnce(Return(false));
    EXPECT_FALSE(read(*backend.backend, makeStorageRequest(environment), std::move(observation.match_meta)));
    EXPECT_EQ(environment.device_pool->refCount(environment.block_id), ref_count_before);
    EXPECT_FALSE(environment.device_pool->isFrozen(environment.block_id));
    EXPECT_EQ(environment.device_pool->treeRefCount(environment.block_id), 0u);
}

TEST(KVCMLocalTest, PayloadReadTimeoutFreezesOnlyDestinationBlock) {
    auto environment    = makeBackendEnvironment("kvcm_storage_backend_read_timeout");
    auto client_wrapper = std::make_shared<MockClientWrapper>();

    EXPECT_CALL(*client_wrapper, initForPools(_, _, _, _)).WillOnce(Return(true));
    EXPECT_CALL(*client_wrapper, shutdown()).Times(1);
    auto backend =
        makeBackend(environment, singleRankConfig(), client_wrapper, nullptr, nullptr, /*gdr_enabled=*/false);
    ASSERT_TRUE(initSingleRank(*backend.backend, environment));

    kv_cache_manager::Locations locations{
        kv_cache_manager::Location{kv_cache_manager::LocationSpecUnit{"tp0_Fdefault", "read_uri"}}};
    EXPECT_CALL(*client_wrapper, match(_, _, _, _, _, _)).WillOnce(Return(std::make_pair(true, locations)));
    auto observation = match(*backend.backend, makeStorageRequest(environment));
    ASSERT_TRUE(observation.success);
    ASSERT_NE(observation.match_meta, nullptr);

    const auto ref_count_before = environment.device_pool->refCount(environment.block_id);
    client_wrapper->load_status = kv_cache_manager::ClientErrorCode::ER_SDK_TIMEOUT;
    EXPECT_CALL(*client_wrapper, loadKvCachesForTag(_, _, _, _)).Times(0);
    const auto error = readResult(*backend.backend, makeStorageRequest(environment), std::move(observation.match_meta));
    EXPECT_EQ(error.code(), ErrorCode::DEADLINE_EXCEEDED);
    EXPECT_EQ(environment.device_pool->refCount(environment.block_id), ref_count_before + 1);
    EXPECT_EQ(environment.device_pool->treeRefCount(environment.block_id), 1u);
    EXPECT_TRUE(environment.device_pool->isFrozen(environment.block_id));
    EXPECT_EQ(environment.device_pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 1u);

    ScopedReferencedBlocks healthy_blocks(environment.device_pool, 1);
    auto                   healthy_request =
        makeStorageRequest(environment, /*keys=*/{202}, /*local_matched_blocks=*/0, /*block_ids=*/healthy_blocks.get());

    kv_cache_manager::Locations healthy_locations{
        kv_cache_manager::Location{kv_cache_manager::LocationSpecUnit{"tp0_Fdefault", "healthy_read_uri"}}};
    EXPECT_CALL(*client_wrapper, match(_, _, _, _, _, _)).WillOnce(Return(std::make_pair(true, healthy_locations)));
    auto healthy_observation = match(*backend.backend, healthy_request);
    ASSERT_TRUE(healthy_observation.success);
    ASSERT_NE(healthy_observation.match_meta, nullptr);

    client_wrapper->load_status = kv_cache_manager::ClientErrorCode::ER_OK;
    EXPECT_TRUE(read(*backend.backend, healthy_request, std::move(healthy_observation.match_meta)));
    EXPECT_FALSE(environment.device_pool->isFrozen(healthy_blocks.get().front()));

    kv_cache_manager::WriteLocation empty_write_location;
    EXPECT_CALL(*client_wrapper, getWriteLocation(_, _, _, _, _, _, 0))
        .WillOnce(Return(std::make_pair(true, empty_write_location)));
    auto write_task = backend.backend->prepareWrite(healthy_request);
    ASSERT_TRUE(write_task);
    EXPECT_TRUE(backend.backend->write(std::move(write_task)));
    ASSERT_TRUE(waitForBackendOperationsForTest(*backend.backend));

    EXPECT_EQ(environment.device_pool->refCount(environment.block_id), ref_count_before + 1);
    EXPECT_EQ(environment.device_pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 1u);

    backend.backend->shutdown();
    EXPECT_EQ(environment.device_pool->refCount(environment.block_id), ref_count_before + 1);
    EXPECT_TRUE(environment.device_pool->isFrozen(environment.block_id));
    EXPECT_EQ(environment.device_pool->referencedBlocksNum(BlockTreeRefType::FROZEN), 1u);
}

}  // namespace
}  // namespace rtp_llm
