#include <chrono>
#include <memory>
#include <vector>

#include "gtest/gtest.h"
#include "torch/all.h"

#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/DeviceBlockPoolConfigHelper.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"
#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/engine_base/schedulers/BatchDecodeScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/PDFusionRatioScheduler.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/testing/TestBase.h"

namespace rtp_llm {

class LinearReplaySchedulerRegressionTest: public DeviceTestBase {
protected:
    void SetUp() override {
        DeviceTestBase::SetUp();
        model_.num_layers                                    = 4;
        model_.max_seq_len                                   = 256;
        model_.vocab_size                                    = 1024;
        model_.special_tokens.eos_token_id                   = 999;
        model_.attn_config.tokens_per_block                  = 4;
        auto& linear                                         = model_.linear_attention_config;
        linear.linear_num_key_heads                          = 1;
        linear.linear_num_value_heads                        = 1;
        linear.linear_key_head_dim                           = 1;
        linear.linear_value_head_dim                         = 1;
        linear.linear_conv_kernel_dim                        = 2;
        linear.conv_state_dtype                              = DataType::TYPE_FP16;
        runtime_.enable_linear_replay                        = true;
        runtime_.max_generate_batch_size                     = 1;
        runtime_.fifo_scheduler_config.max_batch_tokens_size = 128;
        speculative_.type                                    = SP_TYPE_MTP;
        speculative_.gen_num_per_cycle                       = 3;
        parallelism_.role_type                               = RoleType::DECODE;
    }

    CacheConfig replayConfig() const {
        auto config = test::makeSimpleHybridMhaCacheConfig(4, 64, 4, DataType::TYPE_FP16, 2);
        CacheConfigCreator::configureLinearReplay(config, model_, parallelism_, runtime_, speculative_, true);
        return config;
    }

    ResourceContext resources(const std::shared_ptr<KVCacheManager>& manager, RoleType role) const {
        ResourceContext context;
        context.cache_manager = manager;
        context.role_type     = role;
        context.reuse_cache   = false;
        return context;
    }

    GenerateStreamPtr stream(int length, const ResourceContext& context) const {
        auto input                             = std::make_shared<GenerateInput>();
        input->input_ids                       = torch::ones({length}, torch::kInt32);
        input->generate_config                 = std::make_shared<GenerateConfig>();
        input->generate_config->max_new_tokens = 32;
        return std::make_shared<NormalGenerateStream>(input, model_, runtime_, context, nullptr);
    }

    GenerateStreamPtr pdDecodeStream(const ResourceContext& context) const {
        auto result = stream(6, context);
        // The Decode RPC initializes prompt KV before enqueueing, then includes
        // the Prefill-produced first token when switching to Decode execution.
        result->reportEvent(StreamEvents::CanRun);
        EXPECT_EQ(result->moveToNext(), StreamState::WAITING);
        EXPECT_TRUE(result->hasEvent(StreamEvents::LoadInitiated));
        result->setSeqLength(7);
        result->setIsContextStream(false);
        return result;
    }

    void checkFixedDecodeBootstrap(int prompt_length) {
        runtime_.use_batch_decode_scheduler                                      = true;
        runtime_.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 1;
        auto config                                                              = replayConfig();
        auto manager = std::make_shared<KVCacheManager>(config);
        ASSERT_TRUE(manager->init());
        BatchDecodeScheduler scheduler(runtime_, manager, nullptr);
        auto                 candidate = stream(prompt_length, resources(manager, RoleType::PDFUSION));
        ASSERT_TRUE(scheduler.enqueue(candidate).ok());
        auto scheduled = scheduler.schedule();
        ASSERT_TRUE(scheduled.ok()) << scheduled.status();
        ASSERT_EQ(scheduled->streams.size(), 1);
        EXPECT_EQ(scheduled->streams.front(), candidate);
        ASSERT_FALSE(candidate->hasError()) << candidate->stopReason();
        EXPECT_EQ(candidate->getStatus(), StreamState::RUNNING);
        EXPECT_EQ(candidate->seqLength(), prompt_length);
        EXPECT_EQ(candidate->getCompleteTokenIds()->completeTokenIdsVec(0), std::vector<int>(prompt_length, 1));
        EXPECT_TRUE(candidate->prepareLinearReplayRound().ok());
    }

    void checkRetiringSlotBackpressure(bool pending_bookkeeping, bool cancelled) {
        auto config = replayConfig();
        ASSERT_EQ(config.linear_replay.slotCount(), 1);
        auto manager = std::make_shared<KVCacheManager>(config);
        ASSERT_TRUE(manager->init());
        const auto  context = resources(manager, RoleType::DECODE);
        PDSepConfig pd;
        pd.role_type = RoleType::DECODE;
        FIFOScheduler scheduler(runtime_, model_, pd, parallelism_, manager);
        auto          old = pdDecodeStream(context);
        ASSERT_TRUE(scheduler.enqueue(old).ok());
        auto initial = scheduler.schedule();
        ASSERT_TRUE(initial.ok()) << initial.status();
        ASSERT_EQ(initial->streams.size(), 1);
        ASSERT_EQ(initial->streams.front(), old);
        ASSERT_FALSE(old->hasError()) << old->stopReason();

        std::shared_ptr<void> bookkeeping;
        if (pending_bookkeeping) {
            old->incPendingAsyncBookkeeping();
            bookkeeping =
                std::shared_ptr<void>(nullptr, [old](void*) { old->decPendingAsyncBookkeepingAndMaybeRelease(); });
        }
        auto round = old->prepareLinearReplayRound();
        ASSERT_TRUE(round.ok()) << round.status();
        auto waiting = pdDecodeStream(context);
        ASSERT_TRUE(scheduler.enqueue(waiting).ok());
        if (cancelled) {
            old->reportError(ErrorCode::CANCELLED, "cancel while replay round owns resources");
        } else {
            old->reportEvent(StreamEvents::GenerateDone);
        }

        auto blocked = scheduler.schedule();
        ASSERT_TRUE(blocked.ok()) << blocked.status();
        EXPECT_EQ(old->getStatus(), StreamState::FINISHED);
        ASSERT_FALSE(waiting->hasError()) << waiting->stopReason();
        EXPECT_TRUE(blocked->streams.empty());
        EXPECT_EQ(waiting->getStatus(), StreamState::WAITING);
        EXPECT_EQ(scheduler.waitingStreamsSize(), 1);

        // Finishing host bookkeeping alone cannot recycle a log slot still
        // retained by the dispatched round. Neither ownership may be bypassed.
        bookkeeping.reset();
        auto still_blocked = scheduler.schedule();
        ASSERT_TRUE(still_blocked.ok()) << still_blocked.status();
        ASSERT_FALSE(waiting->hasError()) << waiting->stopReason();
        EXPECT_TRUE(still_blocked->streams.empty());
        round = absl::FailedPreconditionError("round completed");

        auto resumed = scheduler.schedule();
        ASSERT_TRUE(resumed.ok()) << resumed.status();
        ASSERT_EQ(resumed->streams.size(), 1);
        EXPECT_EQ(resumed->streams.front(), waiting);
        EXPECT_FALSE(waiting->hasError()) << waiting->stopReason();
        EXPECT_EQ(waiting->getStatus(), StreamState::RUNNING);
    }

    void checkUnusedReplayReservationDoesNotBlockPreparedStream(bool grouped) {
        // A two-member explicit group must fit the actual scheduler capacity.
        // One completed round still owns one of the two replay slots.
        runtime_.max_generate_batch_size = 2;
        parallelism_.role_type           = RoleType::PDFUSION;
        auto config                      = replayConfig();
        auto groups                      = config.topology().groups();
        for (auto& group : groups) {
            if (group.policy.group_type == CacheGroupType::FULL) {
                group.block_num = 5;  // Four usable blocks after the reserved zero block.
            }
        }
        config.setTopology(std::move(groups), config.topology().layers());
        ASSERT_EQ(config.linear_replay.slotCount(), 2);
        KVCacheConfig options;
        options.reserve_block_ratio = 0;
        PDSepConfig pd;
        pd.role_type = RoleType::PDFUSION;
        auto manager =
            std::make_shared<KVCacheManager>(config, false, nullptr, options, parallelism_, runtime_, speculative_, pd);
        ASSERT_TRUE(manager->init());
        DeviceBlockPoolPtr full_pool;
        for (const auto& group_set : manager->blockTreeCache()->groupSets()) {
            if (group_set->groupType() == CacheGroupType::FULL) {
                ASSERT_EQ(group_set->devicePools().size(), 1);
                full_pool = group_set->devicePools().front();
            }
        }
        ASSERT_NE(full_pool, nullptr);
        ASSERT_EQ(full_pool->totalBlocksNum(), 4);
        const auto    context = resources(manager, RoleType::PDFUSION);
        FIFOScheduler scheduler(runtime_, model_, pd, parallelism_, manager);
        auto          old = stream(2, context);
        ASSERT_TRUE(scheduler.enqueue(old).ok());
        auto initial = scheduler.schedule();
        ASSERT_TRUE(initial.ok()) << initial.status();
        ASSERT_EQ(initial->streams.size(), 1);
        old->setSeqLength(3);
        old->setIsContextStream(false);
        ASSERT_EQ(old->moveToNext(), StreamState::RUNNING);
        auto round = old->prepareLinearReplayRound();
        ASSERT_TRUE(round.ok()) << round.status();
        old->reportEvent(StreamEvents::GenerateDone);
        auto retired = scheduler.schedule();
        ASSERT_TRUE(retired.ok()) << retired.status();
        ASSERT_TRUE(retired->streams.empty());
        ASSERT_EQ(old->getStatus(), StreamState::FINISHED);
        ASSERT_EQ(full_pool->freeBlocksNum(), 4);

        auto waiting  = stream(8, context);
        auto prepared = stream(9, context);
        // Exercise the real pre-enqueue KV initialization entry used by the
        // Decode RPC, with a consistent PDFUSION resource/scheduler role.
        // Nine tokens hold three FULL blocks, but do not reserve a replay slot
        // while the stream is still in its context phase.
        ASSERT_TRUE(prepared->streamCacheResource().initKVBlock().ok());
        ASSERT_EQ(full_pool->freeBlocksNum(), 1);
        ASSERT_EQ(prepared->streamCacheResource().linearReplayLease(), nullptr);
        // Eight tokens need only two of the four usable FULL blocks. The
        // shortage is temporary, and failed allocation must roll back its KV.
        const auto allocation = waiting->streamCacheResource().initKVBlock();
        ASSERT_TRUE(absl::IsUnavailable(allocation)) << allocation;
        ASSERT_EQ(waiting->curBlocksNum(), 0);
        ASSERT_EQ(full_pool->freeBlocksNum(), 1);
        if (grouped) {
            const auto enqueued = scheduler.enqueueGroup({waiting, prepared});
            ASSERT_EQ(enqueued.first.size(), 2);
            ASSERT_TRUE(enqueued.first[0]);
            ASSERT_TRUE(enqueued.first[1]);
        } else {
            ASSERT_TRUE(scheduler.enqueue(waiting).ok());
            ASSERT_TRUE(scheduler.enqueue(prepared).ok());
        }
        auto scheduled = scheduler.schedule();
        ASSERT_TRUE(scheduled.ok()) << scheduled.status();
        EXPECT_EQ(scheduled->streams.size(), 1);
        if (!scheduled->streams.empty()) {
            EXPECT_EQ(scheduled->streams.front(), prepared);
        }
        EXPECT_EQ(waiting->getStatus(), StreamState::WAITING);
        EXPECT_FALSE(waiting->hasError()) << waiting->stopReason();
        EXPECT_EQ(waiting->curBlocksNum(), 0);
        EXPECT_FALSE(waiting->hasEvent(StreamEvents::LoadInitiated));
        EXPECT_EQ(waiting->streamCacheResource().linearReplayLease(), nullptr);
        EXPECT_EQ(prepared->getStatus(), StreamState::RUNNING);
        EXPECT_FALSE(prepared->hasError()) << prepared->stopReason();
        EXPECT_NE(prepared->streamCacheResource().linearReplayLease(), nullptr);
        EXPECT_EQ(full_pool->freeBlocksNum(), 1);
        EXPECT_EQ(scheduler.waitingStreamsSize(), 1);
    }

    ModelConfig                model_;
    RuntimeConfig              runtime_;
    ParallelismConfig          parallelism_;
    SpeculativeExecutionConfig speculative_;
};

TEST_F(LinearReplaySchedulerRegressionTest, CancelledPendingRoundDoesNotFailQueuedDecode) {
    checkRetiringSlotBackpressure(/*pending_bookkeeping=*/true, /*cancelled=*/true);
}

TEST_F(LinearReplaySchedulerRegressionTest, FinishedRoundOwnershipDoesNotFailQueuedDecode) {
    checkRetiringSlotBackpressure(/*pending_bookkeeping=*/false, /*cancelled=*/false);
}

TEST_F(LinearReplaySchedulerRegressionTest, RetryableKvShortageDoesNotPinUnusedReplayReservation) {
    checkUnusedReplayReservationDoesNotBlockPreparedStream(/*grouped=*/false);
}

TEST_F(LinearReplaySchedulerRegressionTest, RetryableKvShortageDoesNotPinUnusedGroupReplayReservation) {
    checkUnusedReplayReservationDoesNotBlockPreparedStream(/*grouped=*/true);
}

TEST_F(LinearReplaySchedulerRegressionTest, TerminalStreamCannotReacquireReplayReservation) {
    auto manager = std::make_shared<KVCacheManager>(replayConfig());
    ASSERT_TRUE(manager->init());
    auto cancelled = stream(6, resources(manager, RoleType::PDFUSION));
    cancelled->reportError(ErrorCode::CANCELLED, "cancel before replay reservation");
    ASSERT_EQ(cancelled->moveToNext(), StreamState::FINISHED);
    ASSERT_TRUE(cancelled->streamCacheResource().isResourceReleased());
    // Cancellation can finish between the scheduler's precheck and reserve.
    EXPECT_FALSE(cancelled->streamCacheResource().reserveLinearReplaySlot());
    EXPECT_EQ(cancelled->streamCacheResource().linearReplayLease(), nullptr);
    EXPECT_NE(manager->acquireLinearReplaySlot(), nullptr);
}

TEST_F(LinearReplaySchedulerRegressionTest, FixedDecodeBootstrapKeepsBoundaryCanonicalState) {
    checkFixedDecodeBootstrap(/*prompt_length=*/9);
}

TEST_F(LinearReplaySchedulerRegressionTest, FixedDecodeBootstrapSupportsNonBoundaryPrompt) {
    checkFixedDecodeBootstrap(/*prompt_length=*/10);
}

TEST_F(LinearReplaySchedulerRegressionTest, SynchronousDecodeReservesReplayProposalPages) {
    auto manager = std::make_shared<KVCacheManager>(replayConfig());
    ASSERT_TRUE(manager->init());
    auto candidate = stream(7, resources(manager, RoleType::PDFUSION));
    candidate->setReserveStep(speculative_.gen_num_per_cycle);
    candidate->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(candidate->moveToNext(), StreamState::RUNNING);
    candidate->setIsContextStream(false);
    ASSERT_EQ(candidate->moveToNext(), StreamState::RUNNING);
    const auto&  blocks   = candidate->streamCacheResource().kvCache().blocks(0, "linear");
    const size_t required = (candidate->seqLength() + 3) / 4 + candidate->reserveStep() - 1;
    ASSERT_GE(blocks.size(), required);
    for (size_t index = 1; index < required; ++index) {
        EXPECT_GT(blocks[index], 0);
    }
}

TEST_F(LinearReplaySchedulerRegressionTest, RatioPromotionWaitsForRetiringReplayLease) {
    parallelism_.role_type = RoleType::PDFUSION;
    auto manager           = std::make_shared<KVCacheManager>(replayConfig());
    ASSERT_TRUE(manager->init());
    const auto  context = resources(manager, RoleType::PDFUSION);
    PDSepConfig pd;
    pd.role_type = RoleType::PDFUSION;
    PDFusionRatioScheduler scheduler(runtime_, model_, pd, parallelism_, manager);
    auto                   old = stream(6, context);
    old->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(old->moveToNext(), StreamState::RUNNING);
    old->setIsContextStream(false);
    ASSERT_EQ(old->moveToNext(), StreamState::RUNNING);
    auto round = old->prepareLinearReplayRound();
    ASSERT_TRUE(round.ok()) << round.status();
    old->reportEvent(StreamEvents::GenerateDone);
    ASSERT_EQ(old->moveToNext(), StreamState::FINISHED);

    auto waiting = stream(6, context);
    waiting->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(waiting->moveToNext(), StreamState::RUNNING);
    waiting->setIsContextStream(false);
    scheduler.pending_decode_streams_.push_back(waiting);
    EXPECT_FALSE(scheduler.promotePendingDecodeStreams());
    ASSERT_FALSE(waiting->hasError()) << waiting->stopReason();
    EXPECT_EQ(scheduler.pendingDecodeStreamsSize(), 1);
    EXPECT_EQ(scheduler.runningStreamsSize(), 0);
    round = absl::FailedPreconditionError("round completed");
    EXPECT_TRUE(scheduler.promotePendingDecodeStreams());
    EXPECT_EQ(scheduler.pendingDecodeStreamsSize(), 0);
    EXPECT_EQ(scheduler.runningStreamsSize(), 1);
    EXPECT_FALSE(waiting->hasError()) << waiting->stopReason();
}

TEST_F(LinearReplaySchedulerRegressionTest, PipelineExecutorKeepsLegacyLinearCacheContract) {
    ASSERT_TRUE(replayConfig().linear_replay.enabled());
    parallelism_.pp_size = 2;
    // PPExecutor has no LinearReplayRound producer, so publishing a log pool
    // there would require metadata its existing attention path never receives.
    auto config = replayConfig();
    EXPECT_FALSE(config.linear_replay.enabled());
    EXPECT_TRUE(config.isLegacyLinearGroup(static_cast<int>(config.topology().groupIdForTag("linear"))));
}

TEST_F(LinearReplaySchedulerRegressionTest, FixedBatchCapacityIncludesItsConfiguredBatchSize) {
    runtime_.use_batch_decode_scheduler                                      = true;
    runtime_.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 2;
    auto config                                                              = replayConfig();
    EXPECT_GE(config.linear_replay.slotCount(), 2);
    auto manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(manager->init());
    BatchDecodeScheduler scheduler(runtime_, manager, nullptr);
    const auto           context = resources(manager, RoleType::PDFUSION);
    auto                 first   = stream(6, context);
    auto                 second  = stream(6, context);
    ASSERT_TRUE(scheduler.enqueue(first).ok());
    ASSERT_TRUE(scheduler.enqueue(second).ok());
    auto scheduled = scheduler.schedule();
    ASSERT_TRUE(scheduled.ok()) << scheduled.status();
    ASSERT_EQ(scheduled->streams.size(), 2);
    for (const auto& candidate : scheduled->streams) {
        EXPECT_FALSE(candidate->hasError()) << candidate->stopReason();
        EXPECT_EQ(candidate->getStatus(), StreamState::RUNNING);
        EXPECT_TRUE(candidate->prepareLinearReplayRound().ok());
    }
}

TEST_F(LinearReplaySchedulerRegressionTest, FixedBatchRejectsUpdatesBeyondReplayCapacity) {
    runtime_.use_batch_decode_scheduler = true;
    runtime_.max_generate_batch_size    = 2;
    auto manager                        = std::make_shared<KVCacheManager>(replayConfig());
    ASSERT_TRUE(manager->init());
    BatchDecodeScheduler scheduler(runtime_, manager, nullptr);

    const auto rejected = scheduler.updateSchedulerInfo(R"({"batch_size":3,"mode":"prefill"})");
    EXPECT_TRUE(absl::IsInvalidArgument(rejected)) << rejected;
    EXPECT_EQ(scheduler.batch_size_, 1u);
    EXPECT_EQ(scheduler.scheduler_type_, BatchDecodeScheduler::kBatchDecode);

    const auto accepted = scheduler.updateSchedulerInfo(R"({"batch_size":2,"mode":"prefill"})");
    ASSERT_TRUE(accepted.ok()) << accepted;
    EXPECT_EQ(scheduler.batch_size_, 2u);
    EXPECT_EQ(scheduler.scheduler_type_, BatchDecodeScheduler::kBatchPrefill);
}

#if USING_CUDA && !defined(USE_PPU)
TEST_F(LinearReplaySchedulerRegressionTest, PinnedMlaUsesFixedBatchWidthAndChecksUpdatesAgainstActualSlots) {
    model_.model_type                                                        = "glm_5";
    model_.attn_config.indexer_topk                                          = 128;
    runtime_.use_batch_decode_scheduler                                      = true;
    runtime_.max_generate_batch_size                                         = 1;
    runtime_.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 2;
    KVCacheConfig kv;
    kv.enable_memory_cache   = false;
    kv.dsa_mla_host_cache_mb = 1;
    kv.test_block_num        = 8192;

    CacheConfig config;
    config.layer_num          = 1;
    config.use_mla            = true;
    config.is_sparse          = true;
    config.seq_size_per_block = 64;
    const auto policy         = defaultCacheGroupPolicy(CacheGroupType::FULL);
    config.setTopology(
        {{"default", test::makeResolvedMlaSpec(DataType::TYPE_BF16, 16, 8, 64, "default"), policy},
         {"indexer_kv", test::makeResolvedOpaqueSpec(false, "indexer_kv", DataType::TYPE_UINT8, 1024, 64), policy}},
        {{0, {"default", "indexer_kv"}}});
    const auto plan = [&] {
        return CacheConfigCreator::planMlaHostCache(
            config, model_, runtime_, kv, parallelism_, std::nullopt, std::nullopt, false);
    };
    const auto initial = plan();
    ASSERT_TRUE(initial.pinnedDecode());
    EXPECT_EQ(initial.decode_resident_blocks, 4u);
    EXPECT_EQ(initial.decode_batch_capacity, 2u);

    // Bigger explicit working sets can accept correspondingly wider request batches.
    kv.dsa_mla_resident_tokens = 3 * 128;
    config.mla_host_cache      = plan();
    ASSERT_EQ(config.mla_host_cache.decode_batch_capacity, 3u);
    config.finalizeBlockNums(config.mla_host_cache.logical_blocks, runtime_);
    auto                 manager = std::make_shared<KVCacheManager>(config);
    BatchDecodeScheduler scheduler(runtime_, manager, nullptr);
    EXPECT_TRUE(scheduler.updateSchedulerInfo(R"({"batch_size":3,"mode":"decode"})").ok());
    for (const std::string mode : {"prefill", "decode"}) {
        const auto rejected = scheduler.updateSchedulerInfo(R"({"batch_size":4,"mode":")" + mode + R"("})");
        EXPECT_TRUE(absl::IsInvalidArgument(rejected)) << rejected;
        EXPECT_EQ(scheduler.batch_size_, 3u);
        EXPECT_EQ(scheduler.scheduler_type_, BatchDecodeScheduler::kBatchDecode);
    }
}

namespace {

// Admission needs the FULL cache token capacity, without allocating CUDA KV.
class AdmissionCacheCapacity: public CoordinatorCacheManager {
public:
    using CoordinatorCacheManager::CoordinatorCacheManager;

    size_t maxAvailableTokensNum() const override {
        return 1024;
    }
};

}  // namespace

TEST(LoopSwaSchedulerAdmissionTest, FiniteReuseTailRequiresCompatibleRing) {
    rtp_llm::initLogger();
    struct TestCase {
        const char* tag;
        int         base_block;
        int         physical_block;
        int         kernel_block;
        bool        shared_chunk_state;
        const char* error_text;
    };
    const TestCase cases[] = {
        {"loop_swa_kv", 64, 64, 64, false, nullptr},
        {"swa", 64, 64, 64, false, "requires reuse_cache_tail_blocks"},
        {"loop_swa_kv", 64, 128, 128, false, "requires base block size"},
        {"loop_swa_kv", 128, 128, 64, false, "requires matching physical and kernel block sizes"},
        {"loop_swa_kv", 128, 128, 128, true, "requires reuse_cache_tail_blocks"},
    };

    ModelConfig model;
    model.max_seq_len = 1024;
    model.vocab_size  = 1024;
    RuntimeConfig runtime;
    runtime.fifo_scheduler_config.prefill_chunk_size = 256;
    PDSepConfig pd;
    pd.role_type = RoleType::PREFILL;
    ParallelismConfig parallelism;

    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.error_text ? test_case.error_text : "bounded loop");
        auto config = test::makeSimpleMhaCacheConfig(1, 64, test_case.base_block, DataType::TYPE_FP16, 1, 4);
        config.reuse_cache_tail_blocks = 3;
        auto policy                    = defaultCacheGroupPolicy(CacheGroupType::SWA);
        policy.enable_prefix_reuse     = true;
        policy.shared_chunk_state      = test_case.shared_chunk_state;
        policy.active_tail_blocks      = test_case.shared_chunk_state ? 1 : 3;
        policy.sliding_window_size     = 128;
        auto spec                      = test::makeResolvedOpaqueSpec(
            false, test_case.tag, DataType::TYPE_FP16, test_case.physical_block, test_case.physical_block);
        spec->kernel_seq_size_per_block = test_case.kernel_block;
        config.setTopology({config.groups().front(), {test_case.tag, spec, policy, 64}},
                           {{0, {"default", test_case.tag}}});

        auto manager                  = std::make_shared<KVCacheManager>(config);
        manager->coordinator_manager_ = std::make_shared<AdmissionCacheCapacity>(config);
        ResourceContext context;
        context.cache_manager = manager;
        context.role_type     = pd.role_type;
        context.reuse_cache   = true;
        FIFOScheduler scheduler(runtime, model, pd, parallelism, manager);

        for (const bool grouped : {false, true}) {
            SCOPED_TRACE(grouped);
            auto input                             = std::make_shared<GenerateInput>();
            input->input_ids                       = torch::ones({641}, torch::kInt32);
            input->generate_config                 = std::make_shared<GenerateConfig>();
            input->generate_config->max_new_tokens = 8;
            auto stream = std::make_shared<NormalGenerateStream>(input, model, runtime, context, nullptr);
            ASSERT_TRUE(stream->chunkedPrefillEnabled());
            ASSERT_TRUE(stream->streamCacheResource().reuseCache());

            bool accepted;
            if (grouped) {
                auto enqueued = scheduler.enqueueGroup({stream});
                ASSERT_EQ(enqueued.first.size(), 1u);
                accepted = enqueued.first.front();
            } else {
                accepted = scheduler.enqueue(stream).ok();
            }

            EXPECT_EQ(accepted, test_case.error_text == nullptr) << stream->stopReason();
            if (test_case.error_text) {
                EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
                EXPECT_NE(stream->stopReason().find(test_case.error_text), std::string::npos);
            }
        }
    }
}

TEST(LoopSwaSchedulerAdmissionTest, WholePrefillRequestsKeepTheirOutputModeAndShareTheBudget) {
    ModelConfig model;
    model.max_seq_len             = 1024;
    model.vocab_size              = 1024;
    auto config                   = test::makeSimpleMhaCacheConfig(1, 64, 64, DataType::TYPE_FP16, 1, 4);
    auto manager                  = std::make_shared<KVCacheManager>(config);
    manager->coordinator_manager_ = std::make_shared<AdmissionCacheCapacity>(config);
    ResourceContext context;
    context.cache_manager = manager;
    context.role_type     = RoleType::PREFILL;
    RuntimeConfig runtime;
    runtime.fifo_scheduler_config.prefill_chunk_size = 128;
    PDSepConfig pd;
    pd.role_type = RoleType::PREFILL;
    FIFOScheduler scheduler(runtime, model, pd, ParallelismConfig{}, manager);
    auto          make_whole_stream = [&](int tokens, int rows = 1) {
        auto input                                             = std::make_shared<GenerateInput>();
        input->input_ids                                       = torch::ones({tokens}, torch::kInt32);
        input->generate_config                                 = std::make_shared<GenerateConfig>();
        input->generate_config->max_new_tokens                 = 8;
        input->generate_config->return_logits                  = true;
        input->generate_config->num_return_sequences           = rows;
        RuntimeConfig whole_runtime                            = runtime;
        whole_runtime.fifo_scheduler_config.prefill_chunk_size = 0;
        return std::make_shared<NormalGenerateStream>(input, model, whole_runtime, context, nullptr);
    };
    auto                         first  = make_whole_stream(100);
    auto                         second = make_whole_stream(40);
    std::list<GenerateStreamPtr> streams{first, second};
    auto                         selected = scheduler.selectPrefillPrefix(streams);
    ASSERT_EQ(selected.size(), 1u);
    EXPECT_EQ(selected.front(), first);
    EXPECT_FALSE(first->chunkedPrefillEnabled());
    EXPECT_FALSE(second->chunkedPrefillEnabled());
    streams.pop_front();
    selected = scheduler.selectPrefillPrefix(streams);
    ASSERT_EQ(selected.size(), 1u);
    EXPECT_EQ(selected.front(), second);
    EXPECT_FALSE(second->chunkedPrefillEnabled());

    auto oversized = make_whole_stream(72, 2);
    ASSERT_EQ(oversized->currentBatchSize(), 2);
    streams = {oversized};
    EXPECT_TRUE(scheduler.selectPrefillPrefix(streams).empty());
    EXPECT_EQ(oversized->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_NE(oversized->stopReason().find("whole-segment prefill"), std::string::npos);
    EXPECT_FALSE(oversized->chunkedPrefillEnabled());
}

TEST(PinnedMlaLoopCacheConfigTest, LeavesLoopSwaOnDevice) {
    ModelConfig model;
    model.model_type               = "glm_5";
    model.attn_config.indexer_topk = 128;
    RuntimeConfig runtime;
    runtime.max_generate_batch_size = 1;
    ParallelismConfig parallelism;
    parallelism.role_type = RoleType::DECODE;
    KVCacheConfig kv;
    kv.enable_memory_cache   = false;
    kv.dsa_mla_host_cache_mb = 1;
    kv.test_block_num        = 8192;

    CacheConfig config;
    config.layer_num          = 2;
    config.use_mla            = true;
    config.is_sparse          = true;
    config.seq_size_per_block = 64;
    const auto full           = defaultCacheGroupPolicy(CacheGroupType::FULL);
    auto       swa            = defaultCacheGroupPolicy(CacheGroupType::SWA);
    swa.enable_prefix_reuse   = true;
    swa.active_tail_blocks    = 3;
    swa.sliding_window_size   = 128;
    config.setTopology(
        {{"default", test::makeResolvedMlaSpec(DataType::TYPE_BF16, 16, 8, 64, "default"), full},
         {"indexer_kv", test::makeResolvedOpaqueSpec(false, "indexer_kv", DataType::TYPE_UINT8, 1024, 64), full},
         {"loop_swa_kv", test::makeResolvedMlaSpec(DataType::TYPE_BF16, 16, 8, 64, "loop_swa_kv"), swa}},
        {{0, {"default", "indexer_kv"}}, {1, {"loop_swa_kv"}}});

    const auto plan = CacheConfigCreator::planMlaHostCache(
        config, model, runtime, kv, parallelism, std::nullopt, std::nullopt, false);
    ASSERT_TRUE(plan.pinnedDecode());
    config.mla_host_cache = plan;
    config.finalizeBlockNums(plan.logical_blocks, runtime);
    const auto global_pool = DeviceBlockPoolConfigHelper::createConfigForGroup(config, config.group("default"));
    const auto local_pool  = DeviceBlockPoolConfigHelper::createConfigForGroup(config, config.group("loop_swa_kv"));
    ASSERT_EQ(global_pool.memory_layouts.size(), 1);
    ASSERT_EQ(local_pool.memory_layouts.size(), 1);
    EXPECT_EQ(global_pool.memory_layouts.front().host_block_count, plan.decode_host_blocks);
    EXPECT_EQ(local_pool.memory_layouts.front().host_block_count, 0u);
    EXPECT_EQ(local_pool.physical_block_count, plan.logical_blocks);

    const auto full_bytes             = config.blockSizeBytesForGroup("default");
    const auto swa_bytes              = config.blockSizeBytesForGroup("loop_swa_kv");
    const auto indexer_bytes          = config.blockSizeBytesForGroup("indexer_kv");
    const auto available_bytes        = kv.test_block_num * (full_bytes + swa_bytes + indexer_bytes);
    const auto per_logical_page_bytes = swa_bytes + indexer_bytes + 2 * sizeof(int32_t) * 64 + sizeof(int64_t);
    const auto workspace_bytes        = plan.decode_resident_blocks * (full_bytes + 20 * 64) + 4096;
    const auto planned_bytes          = per_logical_page_bytes * plan.logical_blocks
                               + full_bytes * plan.decodeDeviceBlocks(plan.logical_blocks) + workspace_bytes;
    EXPECT_LE(planned_bytes, available_bytes);
    EXPECT_GT(planned_bytes + full_bytes + per_logical_page_bytes, available_bytes);

    SpeculativeExecutionConfig speculative;
    speculative.type              = SP_TYPE_MTP;
    speculative.gen_num_per_cycle = 3;
    const auto plan_speculative   = [&] {
        return CacheConfigCreator::planMlaHostCache(
            config, model, runtime, kv, parallelism, std::nullopt, speculative, false);
    };
    const auto without_prompt = plan_speculative();
    kv.multi_task_prompt_tokens["task"].resize(16'384);
    const auto tokens_only = plan_speculative();
    ASSERT_TRUE(tokens_only.pinnedDecode());
    EXPECT_EQ(tokens_only.logical_blocks, without_prompt.logical_blocks);
    EXPECT_EQ(tokens_only.decode_resident_blocks, without_prompt.decode_resident_blocks);

    const auto eager_prompt = CacheConfigCreator::planMlaHostCache(
        config, model, runtime, kv, parallelism, std::nullopt, std::nullopt, false);
    ASSERT_TRUE(eager_prompt.pinnedDecode());
    EXPECT_LT(eager_prompt.logical_blocks, plan.logical_blocks);
}
#endif

TEST_F(LinearReplaySchedulerRegressionTest, PdfusionAdmissionReservesReplayBeforePrefill) {
    for (bool grouped : {false, true}) {
        SCOPED_TRACE(grouped);
        auto config  = replayConfig();
        auto manager = std::make_shared<KVCacheManager>(config);
        ASSERT_TRUE(manager->init());
        const auto  context = resources(manager, RoleType::PDFUSION);
        PDSepConfig pd;
        pd.role_type = RoleType::PDFUSION;
        FIFOScheduler scheduler(runtime_, model_, pd, parallelism_, manager);
        auto          old = stream(6, context);
        ASSERT_TRUE(scheduler.enqueue(old).ok());
        auto initial = scheduler.schedule();
        ASSERT_TRUE(initial.ok()) << initial.status();
        ASSERT_EQ(initial->streams.size(), 1);
        ASSERT_TRUE(old->isContextStream());
        ASSERT_NE(old->streamCacheResource().linearReplayLease(), nullptr);

        // Prefill has committed its first output; the first Decode round now
        // retains the lease even after the scheduler releases the old stream.
        old->setSeqLength(7);
        old->setIsContextStream(false);
        ASSERT_EQ(old->moveToNext(), StreamState::RUNNING);
        auto round = old->prepareLinearReplayRound();
        ASSERT_TRUE(round.ok()) << round.status();
        old->reportEvent(StreamEvents::GenerateDone);
        auto waiting = stream(6, context);
        if (grouped) {
            const auto enqueued = scheduler.enqueueGroup({waiting});
            ASSERT_EQ(enqueued.first.size(), 1);
            ASSERT_TRUE(enqueued.first.front());
        } else {
            ASSERT_TRUE(scheduler.enqueue(waiting).ok());
        }
        auto blocked = scheduler.schedule();
        ASSERT_TRUE(blocked.ok()) << blocked.status();
        EXPECT_TRUE(blocked->streams.empty());
        EXPECT_EQ(old->getStatus(), StreamState::FINISHED);
        EXPECT_EQ(waiting->getStatus(), StreamState::WAITING);
        EXPECT_FALSE(waiting->hasError()) << waiting->stopReason();
        EXPECT_EQ(waiting->curBlocksNum(), 0);
        EXPECT_EQ(scheduler.waitingStreamsSize(), 1);

        round        = absl::FailedPreconditionError("round completed");
        auto resumed = scheduler.schedule();
        ASSERT_TRUE(resumed.ok()) << resumed.status();
        ASSERT_EQ(resumed->streams.size(), 1);
        EXPECT_EQ(resumed->streams.front(), waiting);
        EXPECT_EQ(waiting->getStatus(), StreamState::RUNNING);
        EXPECT_TRUE(waiting->isContextStream());
        EXPECT_FALSE(waiting->hasError()) << waiting->stopReason();
        EXPECT_NE(waiting->streamCacheResource().linearReplayLease(), nullptr);
    }
}

TEST_F(LinearReplaySchedulerRegressionTest, FixedBatchWaitsForEveryReplayReservation) {
    runtime_.use_batch_decode_scheduler                                      = true;
    runtime_.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 2;
    auto config                                                              = replayConfig();
    auto manager                                                             = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(manager->init());
    const auto           context = resources(manager, RoleType::PDFUSION);
    auto                 now     = std::chrono::steady_clock::time_point{};
    const auto           timeout = std::chrono::milliseconds(10);
    BatchDecodeScheduler scheduler(runtime_, manager, nullptr, 0, timeout, [&now] { return now; });
    auto                 first  = stream(6, context);
    auto                 second = stream(6, context);
    ASSERT_TRUE(scheduler.enqueue(first).ok());
    ASSERT_TRUE(scheduler.enqueue(second).ok());
    auto initial = scheduler.schedule();
    ASSERT_TRUE(initial.ok()) << initial.status();
    ASSERT_EQ(initial->streams.size(), 2);
    auto round = first->prepareLinearReplayRound();
    ASSERT_TRUE(round.ok()) << round.status();
    first->reportEvent(StreamEvents::GenerateDone);
    second->reportEvent(StreamEvents::GenerateDone);
    auto next_first  = stream(6, context);
    auto next_second = stream(6, context);
    ASSERT_TRUE(scheduler.enqueue(next_first).ok());
    ASSERT_TRUE(scheduler.enqueue(next_second).ok());

    // Keep the old round alive past the KV allocation timeout while retrying admission.
    for (int attempt = 0; attempt < 2; ++attempt) {
        auto blocked = scheduler.schedule();
        ASSERT_TRUE(blocked.ok()) << blocked.status();
        EXPECT_TRUE(blocked->streams.empty());
        for (const auto& waiting : {next_first, next_second}) {
            EXPECT_EQ(waiting->getStatus(), StreamState::WAITING);
            EXPECT_FALSE(waiting->hasError()) << waiting->stopReason();
            EXPECT_EQ(waiting->curBlocksNum(), 0);
            EXPECT_EQ(waiting->streamCacheResource().linearReplayLease(), nullptr);
        }
        now += timeout * 2;
    }
    round        = absl::FailedPreconditionError("round completed");
    auto resumed = scheduler.schedule();
    ASSERT_TRUE(resumed.ok()) << resumed.status();
    ASSERT_EQ(resumed->streams.size(), 2);
    for (const auto& candidate : resumed->streams) {
        EXPECT_EQ(candidate->getStatus(), StreamState::RUNNING);
        EXPECT_FALSE(candidate->hasError()) << candidate->stopReason();
        EXPECT_TRUE(candidate->prepareLinearReplayRound().ok());
    }
}

TEST_F(LinearReplaySchedulerRegressionTest, FixedDecodeBootstrapSupportsSingleTokenPrompt) {
    checkFixedDecodeBootstrap(/*prompt_length=*/1);
}

TEST_F(LinearReplaySchedulerRegressionTest, FixedDecodeKeepsLegacyAndFullCacheBootstrap) {
    runtime_.use_batch_decode_scheduler                                      = true;
    runtime_.batch_decode_scheduler_config.batch_decode_scheduler_batch_size = 1;
    for (bool full_only : {false, true}) {
        SCOPED_TRACE(full_only);
        runtime_.enable_linear_replay = full_only;
        auto config = full_only ? test::makeSimpleMhaCacheConfig(4, 64, 4, DataType::TYPE_FP16) : replayConfig();
        CacheConfigCreator::configureLinearReplay(config, model_, parallelism_, runtime_, speculative_, true);
        ASSERT_FALSE(config.linear_replay.enabled());
        auto manager = std::make_shared<KVCacheManager>(config);
        ASSERT_TRUE(manager->init());
        BatchDecodeScheduler scheduler(runtime_, manager, nullptr);
        auto                 candidate = stream(9, resources(manager, RoleType::PDFUSION));
        ASSERT_TRUE(scheduler.enqueue(candidate).ok());
        auto scheduled = scheduler.schedule();
        ASSERT_TRUE(scheduled.ok()) << scheduled.status();
        ASSERT_EQ(scheduled->streams.size(), 1);
        EXPECT_FALSE(candidate->hasError()) << candidate->stopReason();
        EXPECT_EQ(candidate->getStatus(), StreamState::RUNNING);
        EXPECT_EQ(candidate->seqLength(), 9);
        EXPECT_EQ(candidate->streamCacheResource().linearReplayLease(), nullptr);
    }
}

TEST_F(LinearReplaySchedulerRegressionTest, ReplayTailPrivatizationCanReclaimEvictableCache) {
    for (const bool spare : {false, true}) {
        SCOPED_TRACE(spare);
        auto config          = test::makeSimpleLinearCacheConfig(1, spare ? 3 : 2, 4, DataType::TYPE_FP16, 1, 1);
        config.linear_replay = LinearReplayPlan::create({0}, 1, 4, {1, 1}, {1, 1}, false, DataType::TYPE_FP16, 1);
        auto manager         = std::make_shared<KVCacheManager>(config);
        ASSERT_TRUE(manager->init());
        const auto cache = manager->blockTreeCache();
        ASSERT_NE(cache, nullptr);
        // Keep the checkpoints cached until tail privatization requests reclamation.
        block_tree_cache_test::BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, Tier::DEVICE, 0.0);
        ASSERT_EQ(cache->groupSets().size(), 1);
        const auto pool   = cache->groupSets().front()->devicePools().front();
        auto       blocks = pool->malloc(spare ? 2 : 1);
        ASSERT_TRUE(blocks.has_value());
        pool->incRef(*blocks);

        // One immutable Prefill checkpoint is shared with the active request.
        // A second, unrelated cached checkpoint is the reclaimable spare block.
        std::vector<std::vector<GroupSetResource>> cached(1, std::vector<GroupSetResource>(1));
        cached[0][0].device_blocks = {blocks->at(0)};
        cache->insert({100}, cached, Tier::DEVICE);
        if (spare) {
            cached[0][0].device_blocks = {blocks->at(1)};
            cache->insert({200}, cached, Tier::DEVICE);
            pool->decRef(blocks->at(1));
        }
        ASSERT_EQ(pool->freeBlocksNum(), 0);

        auto resource = std::make_shared<BatchKVCacheResource>();
        resource->resetBatchSize(1);
        resource->initGroups(config.topologyPtr());
        const auto source = blocks->at(0);
        resource->setBatchBlocks(0, "linear", {source});
        const auto release_request =
            std::shared_ptr<void>(nullptr, [pool, resource](void*) { pool->decRef(resource->blocks(0, "linear")); });
        ASSERT_EQ(pool->treeRefCount(source), 1u);
        if (!spare) {
            EXPECT_FALSE(manager->makeLinearReplayTailsPrivate(resource, 0));
            EXPECT_EQ(resource->blocks(0, "linear").front(), source);
            EXPECT_EQ(pool->treeRefCount(source), 1u);
            continue;
        }

        ASSERT_TRUE(manager->makeLinearReplayTailsPrivate(resource, 0));
        const auto tail = resource->blocks(0, "linear").front();
        EXPECT_TRUE(pool->isExclusiveRequestBlock(tail));
        EXPECT_EQ(tail, blocks->at(1));
        EXPECT_EQ(pool->treeRefCount(source), 1u);
    }
}

}  // namespace rtp_llm
