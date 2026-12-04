#include <algorithm>
#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "torch/all.h"

#define protected public
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/engine_base/schedulers/PriorityScheduler.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/testing/TestBase.h"

namespace rtp_llm {

namespace {

std::shared_ptr<GenerateConfig> makeConfig(int max_new_tokens, bool pd_sep = false) {
    auto config            = std::make_shared<GenerateConfig>();
    config->max_new_tokens = max_new_tokens;
    config->pd_separation  = pd_sep;
    return config;
}

bool containsStream(const std::list<GenerateStreamPtr>& streams, const GenerateStreamPtr& target) {
    return std::any_of(
        streams.begin(), streams.end(), [&](const GenerateStreamPtr& s) { return s.get() == target.get(); });
}

}  // namespace

class PrioritySchedulerTest: public DeviceTestBase {
protected:
    struct TestEnv {
        std::shared_ptr<KVCacheManager> cache_manager;
        ResourceContext                 resource_context;
        ModelConfig                     model_config;
        RuntimeConfig                   runtime_config;
        PDSepConfig                     pd_sep_config;
        ParallelismConfig               parallelism_config;
    };

    TestEnv makeEnv(int      block_num,
                    int      tokens_per_block,
                    RoleType role_type,
                    int      max_batch_size,
                    int      max_inited_kv_streams = 0,
                    int      prefill_chunk_size    = 0) {
        TestEnv env;
        auto    cache_config =
            test::makeSimpleMhaCacheConfig(1, block_num, tokens_per_block, rtp_llm::DataType::TYPE_FP16, 1, 4);
        env.cache_manager                                               = std::make_shared<KVCacheManager>(cache_config);
        EXPECT_TRUE(env.cache_manager->init());
        env.resource_context.cache_manager                              = env.cache_manager;
        env.resource_context.role_type                                  = role_type;
        env.resource_context.reuse_cache                                = false;
        env.model_config.max_seq_len                                    = 8192;
        env.model_config.attn_config.tokens_per_block                   = tokens_per_block;
        env.runtime_config.max_generate_batch_size                      = max_batch_size;
        env.runtime_config.fifo_scheduler_config.max_batch_tokens_size  = 8192;
        env.runtime_config.fifo_scheduler_config.max_inited_kv_cache_streams = max_inited_kv_streams;
        env.runtime_config.fifo_scheduler_config.prefill_chunk_size     = prefill_chunk_size;
        EXPECT_TRUE(env.runtime_config.fifo_scheduler_config.enable_priority_scheduling);
        env.pd_sep_config.role_type                                     = role_type;
        return env;
    }

    GenerateStreamPtr makeDecodeStream(const TestEnv&          env,
                                       int64_t                 request_id,
                                       int32_t                 priority,
                                       const std::vector<int>& ids,
                                       int                     max_new_tokens = 16) {
        auto input             = std::make_shared<GenerateInput>();
        input->request_id      = request_id;
        input->priority        = priority;
        input->input_ids       = torch::tensor(ids, torch::kInt32);
        input->generate_config = makeConfig(max_new_tokens, /*pd_sep=*/true);
        auto stream            = std::make_shared<NormalGenerateStream>(
            input, env.model_config, env.runtime_config, env.resource_context, nullptr);
        stream->setIsContextStream(false);
        return stream;
    }

    GenerateStreamPtr makePrefillStream(const TestEnv&          env,
                                        int64_t                 request_id,
                                        int32_t                 priority,
                                        const std::vector<int>& ids,
                                        int                     max_new_tokens = 8) {
        auto input             = std::make_shared<GenerateInput>();
        input->request_id      = request_id;
        input->priority        = priority;
        input->input_ids       = torch::tensor(ids, torch::kInt32);
        input->generate_config = makeConfig(max_new_tokens, /*pd_sep=*/env.pd_sep_config.role_type == RoleType::PREFILL);
        return std::make_shared<NormalGenerateStream>(
            input, env.model_config, env.runtime_config, env.resource_context, nullptr);
    }

    void advanceDecodeToRunning(PriorityScheduler& scheduler, const std::vector<GenerateStreamPtr>& streams) {
        for (const auto& s : streams) {
            ASSERT_TRUE(scheduler.enqueue(s).ok());
        }
        // PD Decode initial KV allocation transitions WAITING (initKVBlock) -> RUNNING on next schedule.
        ASSERT_TRUE(scheduler.schedule().ok());
        ASSERT_TRUE(scheduler.schedule().ok());
    }
};

TEST_F(PrioritySchedulerTest, DecodeRunningKvShortageEvictsLowestPriorityInsteadOfNewest) {
    // block_num=7 => 6 usable blocks (1 reserved by BlockPool).
    // Two 2-token PD Decode streams reserve 3 blocks each (prompt 2 + first decode step 1) => 0 free blocks.
    auto              env = makeEnv(/*block_num=*/7, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/8);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    // Enqueue low-priority FIRST (oldest) and high-priority SECOND (newest).
    auto low  = makeDecodeStream(env, /*request_id=*/101, /*priority=*/20, {1, 2});
    auto high = makeDecodeStream(env, /*request_id=*/102, /*priority=*/80, {3, 4});
    advanceDecodeToRunning(scheduler, {low, high});
    ASSERT_EQ(scheduler.runningStreamsSize(), 2);
    ASSERT_EQ(env.cache_manager->availableBlocksNum(), 0u);

    // Both streams grow past their reserved 3rd block into block 4.
    low->setSeqLength(4);
    high->setSeqLength(4);

    auto res = scheduler.schedule();
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res->streams.size(), 1u);
    EXPECT_EQ(res->streams.front().get(), high.get());
    EXPECT_FALSE(high->hasError());
    EXPECT_EQ(high->curBlocksNum(), 4);
    EXPECT_EQ(low->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
}

TEST_F(PrioritySchedulerTest, DefaultPriorityRunningShortageMatchesFifoParity) {
    // When all requests leave priority unset (0 -> default 50), PriorityScheduler takes its
    // uniform-priority fast path and matches FIFOScheduler identically on RUNNING KV shortage.
    auto run_case = [&](bool use_priority, bool newer_finished) -> std::pair<bool, bool> {
        auto env = makeEnv(/*block_num=*/7, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/8);
        std::unique_ptr<FIFOScheduler> scheduler;
        if (use_priority) {
            scheduler = std::make_unique<PriorityScheduler>(
                env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);
        } else {
            scheduler = std::make_unique<FIFOScheduler>(
                env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);
        }
        auto older = makeDecodeStream(env, /*request_id=*/201, /*priority=*/0, {1, 2});
        auto newer = makeDecodeStream(env, /*request_id=*/202, /*priority=*/0, {3, 4});
        EXPECT_TRUE(scheduler->enqueue(older).ok());
        EXPECT_TRUE(scheduler->enqueue(newer).ok());
        EXPECT_TRUE(scheduler->schedule().ok());
        EXPECT_TRUE(scheduler->schedule().ok());
        EXPECT_EQ(env.cache_manager->availableBlocksNum(), 0u);

        older->setSeqLength(4);
        if (newer_finished) {
            newer->reportEvent(StreamEvents::GenerateDone);
        } else {
            newer->setSeqLength(4);
        }
        auto res = scheduler->schedule();
        EXPECT_TRUE(res.ok());
        return {older->getStatus() == StreamState::RUNNING, newer->getStatus() == StreamState::RUNNING};
    };

    for (bool newer_finished : {false, true}) {
        SCOPED_TRACE(newer_finished);
        const auto fifo_outcome     = run_case(/*use_priority=*/false, newer_finished);
        const auto priority_outcome = run_case(/*use_priority=*/true, newer_finished);
        EXPECT_EQ(priority_outcome, fifo_outcome);
        EXPECT_FALSE(fifo_outcome.first);
        EXPECT_EQ(fifo_outcome.second, !newer_finished);
    }
}

TEST_F(PrioritySchedulerTest, DecodeRunningKvShortageSkipsAsyncBusyVictimAndFallsBackToMallocFailed) {
    auto              env = makeEnv(/*block_num=*/7, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/8);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto low  = makeDecodeStream(env, /*request_id=*/301, /*priority=*/10, {1, 2});
    auto high = makeDecodeStream(env, /*request_id=*/302, /*priority=*/90, {3, 4});
    advanceDecodeToRunning(scheduler, {low, high});
    ASSERT_EQ(env.cache_manager->availableBlocksNum(), 0u);

    // Simulate an in-flight async worker still holding low's KV blocks.
    GenerateStream::NormalAsyncDeviceState state;
    state.next_real_seq_len = low->seqLength();
    low->setNormalAsyncDeviceState(std::move(state));
    low->incPendingAsyncBookkeeping();
    auto worker_guard = std::shared_ptr<void>(nullptr, [&](void*) {
        if (low->hasPendingAsyncBookkeeping()) {
            low->decPendingAsyncBookkeepingAndMaybeRelease();
        }
    });

    // No synchronously releasable victim exists: high falls back to MALLOC_FAILED without
    // canceling the async-busy low stream or parking across rounds.
    high->setSeqLength(4);
    auto r1 = scheduler.schedule();
    ASSERT_TRUE(r1.ok());
    EXPECT_EQ(high->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(high->statusInfo().code(), ErrorCode::MALLOC_FAILED);
    EXPECT_EQ(low->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(low->hasError());
    EXPECT_TRUE(containsStream(r1->streams, low));
    EXPECT_TRUE(scheduler.pending_decode_streams_.empty());
}

TEST_F(PrioritySchedulerTest, DecodeConcurrencyLimitPreemptsLowestPriorityRunningStream) {
    auto              env = makeEnv(/*block_num=*/16, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/2);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto low = makeDecodeStream(env, /*request_id=*/401, /*priority=*/20, {1, 2});
    auto mid = makeDecodeStream(env, /*request_id=*/402, /*priority=*/50, {3, 4});
    advanceDecodeToRunning(scheduler, {low, mid});
    ASSERT_EQ(scheduler.runningStreamsSize(), 2);

    // Equal priority must NOT preempt running streams.
    auto equal = makeDecodeStream(env, /*request_id=*/403, /*priority=*/20, {5, 6});
    ASSERT_TRUE(scheduler.enqueue(equal).ok());
    auto res1 = scheduler.schedule();
    ASSERT_TRUE(res1.ok());
    EXPECT_EQ(res1->streams.size(), 2u);
    EXPECT_TRUE(containsStream(res1->streams, low));
    EXPECT_TRUE(containsStream(res1->streams, mid));
    EXPECT_FALSE(low->hasError());

    // Higher priority marks the lowest-priority running stream (low=20) with PRIORITY_PREEMPTED, leaving mid=50 intact.
    auto high = makeDecodeStream(env, /*request_id=*/404, /*priority=*/90, {7, 8});
    ASSERT_TRUE(scheduler.enqueue(high).ok());
    // Round 1: Cancel-style mark on low.
    ASSERT_TRUE(scheduler.schedule().ok());
    EXPECT_TRUE(low->hasError());
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
    EXPECT_FALSE(mid->hasError());

    // Round 2: Reap low via refreshAndReapTerminalStreams and initialize KV for high.
    auto res2 = scheduler.schedule();
    ASSERT_TRUE(res2.ok());
    EXPECT_EQ(low->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
    EXPECT_EQ(res2->streams.size(), 1u);
    EXPECT_TRUE(containsStream(res2->streams, mid));
    EXPECT_GT(high->curBlocksNum(), 0);

    // Round 3: high transitions to RUNNING alongside mid.
    auto res3 = scheduler.schedule();
    ASSERT_TRUE(res3.ok());
    EXPECT_EQ(res3->streams.size(), 2u);
    EXPECT_TRUE(containsStream(res3->streams, mid));
    EXPECT_TRUE(containsStream(res3->streams, high));
    EXPECT_EQ(equal->getStatus(), StreamState::WAITING);
}

TEST_F(PrioritySchedulerTest, DecodeInitialKvShortagePreemptsAndBlocksLowPriorityStealing) {
    // block_num=8 => 7 usable blocks. Running PD Decode streams reserve prompt+1:
    // peer=60 (3 blocks), v1=10 (2 blocks), v2=15 (2 blocks) => 0 free.
    auto              env = makeEnv(/*block_num=*/8, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/8);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto peer = makeDecodeStream(env, /*request_id=*/501, /*priority=*/60, {1, 2});
    auto v1   = makeDecodeStream(env, /*request_id=*/502, /*priority=*/10, {3});
    auto v2   = makeDecodeStream(env, /*request_id=*/503, /*priority=*/15, {4});
    advanceDecodeToRunning(scheduler, {peer, v1, v2});
    ASSERT_EQ(env.cache_manager->availableBlocksNum(), 0u);

    // Enqueue a small low-priority waiter (needs 2 blocks) BEFORE a larger high-priority waiter (needs 3 blocks).
    auto small_low  = makeDecodeStream(env, /*request_id=*/504, /*priority=*/20, {5});
    auto large_high = makeDecodeStream(env, /*request_id=*/505, /*priority=*/90, {6, 7});
    ASSERT_TRUE(scheduler.enqueue(small_low).ok());
    ASSERT_TRUE(scheduler.enqueue(large_high).ok());

    // Round 1: large_high fails initial KV, blocks small_low, and marks lowest-priority victim v1(10).
    ASSERT_TRUE(scheduler.schedule().ok());
    EXPECT_EQ(v1->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
    EXPECT_FALSE(v2->hasError());
    EXPECT_FALSE(peer->hasError());
    EXPECT_EQ(small_low->curBlocksNum(), 0);

    // Round 2: v1 is reaped (2 blocks free); large_high still needs 3 blocks, blocks small_low from stealing,
    // and marks v2(15).
    ASSERT_TRUE(scheduler.schedule().ok());
    EXPECT_EQ(v1->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(v2->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
    EXPECT_FALSE(peer->hasError());
    EXPECT_EQ(small_low->curBlocksNum(), 0);

    // Round 3: v2 is reaped (4 blocks free) -> large_high allocates 3 blocks without small_low stealing.
    ASSERT_TRUE(scheduler.schedule().ok());
    EXPECT_EQ(v2->getStatus(), StreamState::FINISHED);
    EXPECT_FALSE(peer->hasError());
    EXPECT_EQ(large_high->curBlocksNum(), 3);
    EXPECT_EQ(small_low->curBlocksNum(), 0);
}

TEST_F(PrioritySchedulerTest, PrefillWaitingQueueBreaksFifoUnderConcurrencyLimit) {
    auto env = makeEnv(/*block_num=*/32, /*tokens_per_block=*/2, RoleType::PREFILL, /*max_batch_size=*/2);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto low  = makePrefillStream(env, /*request_id=*/601, /*priority=*/20, {1, 2, 3, 4});
    auto mid  = makePrefillStream(env, /*request_id=*/602, /*priority=*/50, {5, 6, 7, 8});
    auto high = makePrefillStream(env, /*request_id=*/603, /*priority=*/90, {9, 10, 11, 12});
    ASSERT_TRUE(scheduler.enqueue(low).ok());
    ASSERT_TRUE(scheduler.enqueue(mid).ok());
    ASSERT_TRUE(scheduler.enqueue(high).ok());

    auto res = scheduler.schedule();
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res->streams.size(), 2u);
    EXPECT_TRUE(containsStream(res->streams, high));
    EXPECT_TRUE(containsStream(res->streams, mid));
    EXPECT_EQ(low->getStatus(), StreamState::WAITING);
}

TEST_F(PrioritySchedulerTest, PrefillChunkedRunningNotPreemptedWhenResourcesSufficient) {
    auto env = makeEnv(/*block_num=*/32,
                       /*tokens_per_block=*/4,
                       RoleType::PREFILL,
                       /*max_batch_size=*/2,
                       /*max_inited_kv_streams=*/0,
                       /*prefill_chunk_size=*/4);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    // Low-priority 12-token prompt takes multiple 4-token chunks, staying RUNNING between rounds.
    auto low = makePrefillStream(env, /*request_id=*/701, /*priority=*/20, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    ASSERT_TRUE(scheduler.enqueue(low).ok());
    auto res1 = scheduler.schedule();
    ASSERT_TRUE(res1.ok());
    ASSERT_EQ(res1->streams.size(), 1u);
    EXPECT_EQ(res1->streams.front().get(), low.get());
    EXPECT_EQ(low->getStatus(), StreamState::RUNNING);

    // Higher-priority prefill arrives while slots and KV are plentiful -> must NOT preempt running low-priority prefill.
    auto high = makePrefillStream(env, /*request_id=*/702, /*priority=*/90, {13, 14, 15, 16});
    ASSERT_TRUE(scheduler.enqueue(high).ok());
    auto res2 = scheduler.schedule();
    ASSERT_TRUE(res2.ok());
    ASSERT_EQ(res2->streams.size(), 1u);
    EXPECT_EQ(res2->streams.front().get(), low.get());
    EXPECT_FALSE(low->hasError());
    EXPECT_EQ(high->getStatus(), StreamState::WAITING);

    // Once low completes naturally, high enters without any preemption.
    low->reportEvent(StreamEvents::GenerateDone);
    auto res3 = scheduler.schedule();
    ASSERT_TRUE(res3.ok());
    ASSERT_EQ(res3->streams.size(), 1u);
    EXPECT_EQ(res3->streams.front().get(), high.get());
    EXPECT_EQ(low->getStatus(), StreamState::FINISHED);
    EXPECT_FALSE(low->hasError());
}

TEST_F(PrioritySchedulerTest, MaxInitedKvStreamsLimitPreemptsLowestPriorityRunning) {
    auto env = makeEnv(/*block_num=*/32,
                       /*tokens_per_block=*/1,
                       RoleType::DECODE,
                       /*max_batch_size=*/4,
                       /*max_inited_kv_streams=*/2);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto low = makeDecodeStream(env, /*request_id=*/801, /*priority=*/15, {1, 2});
    auto mid = makeDecodeStream(env, /*request_id=*/802, /*priority=*/50, {3, 4});
    advanceDecodeToRunning(scheduler, {low, mid});
    ASSERT_EQ(scheduler.runningStreamsSize(), 2);

    auto high = makeDecodeStream(env, /*request_id=*/803, /*priority=*/85, {5, 6});
    ASSERT_TRUE(scheduler.enqueue(high).ok());
    // Round 1: Cancel-style mark on low.
    ASSERT_TRUE(scheduler.schedule().ok());
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);

    // Round 2: Reap low and initialize KV for high.
    ASSERT_TRUE(scheduler.schedule().ok());
    EXPECT_EQ(low->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
    EXPECT_FALSE(mid->hasError());
    EXPECT_GT(high->curBlocksNum(), 0);
}

TEST_F(PrioritySchedulerTest, DefaultPriorityUnsetTreatedAs50WhilePreservingZeroMetricField) {
    auto              env = makeEnv(/*block_num=*/32, /*tokens_per_block=*/1, RoleType::PREFILL, /*max_batch_size=*/2);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto low   = makePrefillStream(env, /*request_id=*/901, /*priority=*/20, {1, 2});
    auto unset = makePrefillStream(env, /*request_id=*/902, /*priority=*/0, {3, 4});
    auto high  = makePrefillStream(env, /*request_id=*/903, /*priority=*/80, {5, 6});
    EXPECT_EQ(unset->priority(), 0);

    ASSERT_TRUE(scheduler.enqueue(low).ok());
    ASSERT_TRUE(scheduler.enqueue(unset).ok());
    ASSERT_TRUE(scheduler.enqueue(high).ok());

    auto res = scheduler.schedule();
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res->streams.size(), 2u);
    EXPECT_TRUE(containsStream(res->streams, high));
    EXPECT_TRUE(containsStream(res->streams, unset));
    EXPECT_EQ(unset->priority(), 0);
    EXPECT_EQ(low->getStatus(), StreamState::WAITING);

    // Decode slot preemption: unset(0 -> 50) preempts low(20), while another unset(0 -> 50) does NOT preempt unset.
    auto decode_env = makeEnv(/*block_num=*/16, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/1);
    PriorityScheduler decode_sched(decode_env.runtime_config,
                                   decode_env.model_config,
                                   decode_env.pd_sep_config,
                                   decode_env.parallelism_config,
                                   decode_env.cache_manager);
    auto              running_low = makeDecodeStream(decode_env, /*request_id=*/904, /*priority=*/20, {7, 8});
    advanceDecodeToRunning(decode_sched, {running_low});

    auto waiting_unset = makeDecodeStream(decode_env, /*request_id=*/905, /*priority=*/0, {9, 10});
    ASSERT_TRUE(decode_sched.enqueue(waiting_unset).ok());
    ASSERT_TRUE(decode_sched.schedule().ok());
    EXPECT_EQ(running_low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);

    ASSERT_TRUE(decode_sched.schedule().ok());
    EXPECT_EQ(running_low->getStatus(), StreamState::FINISHED);
    EXPECT_GT(waiting_unset->curBlocksNum(), 0);
    ASSERT_TRUE(decode_sched.schedule().ok());
    ASSERT_EQ(waiting_unset->getStatus(), StreamState::RUNNING);

    auto second_unset = makeDecodeStream(decode_env, /*request_id=*/906, /*priority=*/0, {11, 12});
    ASSERT_TRUE(decode_sched.enqueue(second_unset).ok());
    auto no_preempt = decode_sched.schedule();
    ASSERT_TRUE(no_preempt.ok());
    EXPECT_FALSE(waiting_unset->hasError());
    EXPECT_EQ(second_unset->getStatus(), StreamState::WAITING);
}

TEST_F(PrioritySchedulerTest, WaitingPreemptionAsyncCleanupNonBlockingCancelFlow) {
    auto              env = makeEnv(/*block_num=*/7, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/8);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto peer = makeDecodeStream(env, /*request_id=*/1001, /*priority=*/90, {1, 2});
    auto low  = makeDecodeStream(env, /*request_id=*/1002, /*priority=*/10, {3, 4});
    advanceDecodeToRunning(scheduler, {peer, low});
    ASSERT_EQ(env.cache_manager->availableBlocksNum(), 0u);

    GenerateStream::NormalAsyncDeviceState state;
    state.next_real_seq_len = low->seqLength();
    low->setNormalAsyncDeviceState(std::move(state));
    low->incPendingAsyncBookkeeping();
    auto worker_guard = std::shared_ptr<void>(nullptr, [&](void*) {
        if (low->hasPendingAsyncBookkeeping()) {
            low->decPendingAsyncBookkeepingAndMaybeRelease();
        }
    });

    auto high = makeDecodeStream(env, /*request_id=*/1003, /*priority=*/90, {5, 6});
    ASSERT_TRUE(scheduler.enqueue(high).ok());

    // Round 1: low is marked PRIORITY_PREEMPTED without blocking.
    auto r1 = scheduler.schedule();
    ASSERT_TRUE(r1.ok());
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
    EXPECT_EQ(high->curBlocksNum(), 0);

    // Round 2: low is reaped non-blockingly even though async worker still owns its blocks.
    auto r2 = scheduler.schedule();
    ASSERT_TRUE(r2.ok());
    EXPECT_EQ(low->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
    EXPECT_TRUE(low->hasPendingLocalCleanup());
    ASSERT_EQ(r2->streams.size(), 1u);
    EXPECT_EQ(r2->streams.front().get(), peer.get());
    EXPECT_EQ(high->getStatus(), StreamState::WAITING);
    EXPECT_EQ(high->curBlocksNum(), 0);

    // Releasing async worker bookkeeping frees low's 3 blocks -> Round 3 admits high.
    low->decPendingAsyncBookkeepingAndMaybeRelease();
    EXPECT_EQ(env.cache_manager->availableBlocksNum(), 3u);
    auto r3 = scheduler.schedule();
    ASSERT_TRUE(r3.ok());
    EXPECT_EQ(high->curBlocksNum(), 3);
}

TEST_F(PrioritySchedulerTest, NonCapacityIncrKvErrorDoesNotPreemptLowerPriorityStream) {
    auto              env = makeEnv(/*block_num=*/8, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/8);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto low  = makeDecodeStream(env, /*request_id=*/1401, /*priority=*/10, {1, 2});
    auto high = makeDecodeStream(env, /*request_id=*/1402, /*priority=*/90, {3, 4});
    advanceDecodeToRunning(scheduler, {low, high});
    ASSERT_EQ(low->getStatus(), StreamState::RUNNING);
    ASSERT_EQ(high->getStatus(), StreamState::RUNNING);

    // Force incrKVBlock() on high to fail with a non-capacity InternalError (fake_inited_).
    high->streamCacheResource().fake_inited_ = true;
    auto batch = scheduler.schedule();
    ASSERT_TRUE(batch.ok());
    EXPECT_EQ(high->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(high->statusInfo().code(), ErrorCode::MALLOC_FAILED);
    // Releasing KV cannot fix a non-capacity error, so low must NOT be preempted.
    EXPECT_EQ(low->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(low->hasError());
    EXPECT_TRUE(containsStream(batch->streams, low));
}

TEST_F(PrioritySchedulerTest, DefaultPriorityAdmitsSmallerWaiterAfterRetryableShortage) {
    auto env = makeEnv(5, 1, RoleType::PREFILL, 8);
    const auto check = [&](FIFOScheduler& scheduler) {
        auto first = makePrefillStream(env, 1101, 0, {1, 2});
        auto large = makePrefillStream(env, 1102, 0, {3, 4, 5});
        auto small = makePrefillStream(env, 1103, 0, {6});
        ASSERT_EQ(env.cache_manager->availableBlocksNum(), 4u);
        for (const auto& stream : {first, large, small}) {
            ASSERT_TRUE(scheduler.enqueue(stream).ok());
        }
        const auto batch = scheduler.schedule();
        ASSERT_TRUE(batch.ok());
        ASSERT_TRUE(containsStream(batch->streams, first));
        ASSERT_EQ(large->getStatus(), StreamState::WAITING);
        ASSERT_FALSE(large->hasError());
        EXPECT_TRUE(containsStream(batch->streams, small));
    };
    {
        SCOPED_TRACE("historical FIFO");
        FIFOScheduler fifo(env.runtime_config, env.model_config, env.pd_sep_config,
                           env.parallelism_config, env.cache_manager);
        check(fifo);
    }
    SCOPED_TRACE("default priority scheduler");
    PriorityScheduler priority(env.runtime_config, env.model_config, env.pd_sep_config,
                               env.parallelism_config, env.cache_manager);
    check(priority);
}

TEST_F(PrioritySchedulerTest, ExecutionModeMismatchDoesNotPreemptWithFreeCapacity) {
    auto env = makeEnv(32, 1, RoleType::DECODE, 8);
    PriorityScheduler scheduler(env.runtime_config, env.model_config, env.pd_sep_config,
                                env.parallelism_config, env.cache_manager);
    auto running = makeDecodeStream(env, 1201, 20, {1, 2});
    advanceDecodeToRunning(scheduler, {running});
    ASSERT_EQ(running->getStatus(), StreamState::RUNNING);
    auto scoring = makePrefillStream(env, 1202, 90, {3}, /*max_new_tokens=*/0);
    ASSERT_TRUE(scheduler.enqueue(scoring).ok());
    ASSERT_GT(env.cache_manager->availableBlocksNum(), scoring->estimateInitialNeedBlocks());
    const auto batch = scheduler.schedule();
    ASSERT_TRUE(batch.ok());
    EXPECT_EQ(scoring->getStatus(), StreamState::WAITING);
    EXPECT_FALSE(running->hasError()) << running->statusInfo().ToString();
}

TEST_F(PrioritySchedulerTest, DecodeGrowthReclaimsFromExhaustedPool) {
    auto env = makeEnv(7, 1, RoleType::DECODE, 8);
    CacheConfig config;
    config.dtype = DataType::TYPE_FP16;
    config.layer_num = 2;
    config.seq_size_per_block = 1;
    auto a = test::makeMhaSpec("a", 1, config.dtype, 1, 4);
    auto b = test::makeMhaSpec("b", 1, config.dtype, 1, 4);
    config.fromGroupedSpecs({a, b}, {{0}, {1}}, {CacheGroupType::FULL, CacheGroupType::FULL}, {"a", "b"});
    config.setGroupBlockLayout({"a", "b"}, {7, 16}, {a->block_size_bytes(), b->block_size_bytes()}, {0, 0});
    env.cache_manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(env.cache_manager->init());
    env.resource_context.cache_manager = env.cache_manager;
    PriorityScheduler scheduler(env.runtime_config, env.model_config, env.pd_sep_config,
                                env.parallelism_config, env.cache_manager);
    auto low = makeDecodeStream(env, 1301, 20, {1, 2});
    auto high = makeDecodeStream(env, 1302, 90, {3, 4});
    advanceDecodeToRunning(scheduler, {low, high});
    ASSERT_EQ(low->getStatus(), StreamState::RUNNING);
    ASSERT_EQ(high->getStatus(), StreamState::RUNNING);
    high->setSeqLength(4);
    ASSERT_GE(env.cache_manager->availableBlocksNum(), 2u);
    const auto batch = scheduler.schedule();
    ASSERT_TRUE(batch.ok());
    EXPECT_TRUE(containsStream(batch->streams, high)) << high->statusInfo().ToString();
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
}

TEST_F(PrioritySchedulerTest, DecodeRunningKvShortageSkipsAsyncBusyLowAndPreemptsSyncReleasableVictim) {
    // 10 blocks -> 9 usable: low1(3) + low2(3) + high(3) = 9 (0 available).
    auto              env = makeEnv(/*block_num=*/10, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/8);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto low1 = makeDecodeStream(env, /*request_id=*/1501, /*priority=*/10, {1, 2});
    auto low2 = makeDecodeStream(env, /*request_id=*/1502, /*priority=*/20, {3, 4});
    auto high = makeDecodeStream(env, /*request_id=*/1503, /*priority=*/90, {5, 6});
    advanceDecodeToRunning(scheduler, {low1, low2, high});
    ASSERT_EQ(env.cache_manager->availableBlocksNum(), 0u);

    GenerateStream::NormalAsyncDeviceState state;
    state.next_real_seq_len = low1->seqLength();
    low1->setNormalAsyncDeviceState(std::move(state));
    low1->incPendingAsyncBookkeeping();
    auto worker_guard = std::shared_ptr<void>(nullptr, [&](void*) {
        if (low1->hasPendingAsyncBookkeeping()) {
            low1->decPendingAsyncBookkeepingAndMaybeRelease();
        }
    });

    // high skips async-busy low1(10), synchronously preempts low2(20), and advances in the same round.
    high->setSeqLength(4);
    auto r1 = scheduler.schedule();
    ASSERT_TRUE(r1.ok());
    EXPECT_TRUE(low2->isFinished());
    EXPECT_EQ(low2->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
    EXPECT_TRUE(containsStream(r1->streams, high)) << high->statusInfo().ToString();
    EXPECT_TRUE(containsStream(r1->streams, low1)) << low1->statusInfo().ToString();
    EXPECT_FALSE(low1->hasError());
    EXPECT_FALSE(high->hasError());
    EXPECT_EQ(high->curBlocksNum(), 4);
    EXPECT_TRUE(scheduler.pending_decode_streams_.empty());
}

TEST_F(PrioritySchedulerTest, WaitingMultiPoolKvShortagePreemptsVictimAndAdmitsHighWaiter) {
    // Two FULL pools, each with 4 blocks (3 usable): low holds 3 in each (0 free), high waiter needs 3 in each.
    auto        env = makeEnv(4, 1, RoleType::DECODE, 8);
    CacheConfig config;
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 2;
    config.seq_size_per_block = 1;
    auto a                    = test::makeMhaSpec("a", 1, config.dtype, 1, 4);
    auto b                    = test::makeMhaSpec("b", 1, config.dtype, 1, 4);
    config.fromGroupedSpecs({a, b}, {{0}, {1}}, {CacheGroupType::FULL, CacheGroupType::FULL}, {"a", "b"});
    config.setGroupBlockLayout({"a", "b"}, {4, 4}, {a->block_size_bytes(), b->block_size_bytes()}, {0, 0});
    env.cache_manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(env.cache_manager->init());
    env.resource_context.cache_manager = env.cache_manager;

    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);
    auto low = makeDecodeStream(env, /*request_id=*/1601, /*priority=*/20, {1, 2});
    advanceDecodeToRunning(scheduler, {low});
    ASSERT_EQ(env.cache_manager->availableBlocksNum(), 0u);

    auto high = makeDecodeStream(env, /*request_id=*/1602, /*priority=*/90, {3, 4});
    ASSERT_TRUE(scheduler.enqueue(high).ok());

    // Round 1: high fails initKVBlock and marks low for Cancel-style preemption.
    ASSERT_TRUE(scheduler.schedule().ok());
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);

    // Round 2: low is reaped across both pools and high is admitted cleanly.
    ASSERT_TRUE(scheduler.schedule().ok());
    EXPECT_EQ(low->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(high->curBlocksNum(), 3);
    EXPECT_FALSE(high->hasError());
}

TEST_F(PrioritySchedulerTest, PdDecodeFirstAllocReservesFirstStepAtomicallyAndPreemptsLow) {
    // 5 blocks -> 4 usable: low(20) holds 3 blocks (prompt 2 + first step 1), leaving 1 free.
    // high(90) also needs 3 blocks: initKVBlock rolls back cleanly to 0 blocks, marks low(20),
    // gets 3 blocks next round, and enters RUNNING immediately when handoff first token arrives.
    auto              env = makeEnv(/*block_num=*/5, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/8);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto low = makeDecodeStream(env, /*request_id=*/1701, /*priority=*/20, {1, 2});
    advanceDecodeToRunning(scheduler, {low});
    ASSERT_EQ(low->getStatus(), StreamState::RUNNING);
    ASSERT_EQ(low->curBlocksNum(), 3);
    ASSERT_EQ(env.cache_manager->availableBlocksNum(), 1u);

    auto high = makeDecodeStream(env, /*request_id=*/1702, /*priority=*/90, {3, 4});
    ASSERT_TRUE(scheduler.enqueue(high).ok());

    // Round 1: high fails initKVBlock (needs 3, only 1 free), rolls back to 0 blocks, marks low(20).
    auto r1 = scheduler.schedule();
    ASSERT_TRUE(r1.ok());
    EXPECT_EQ(high->getStatus(), StreamState::WAITING);
    EXPECT_EQ(high->curBlocksNum(), 0);
    EXPECT_FALSE(high->hasError()) << high->statusInfo().ToString();
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);

    // Round 2: low is reaped; high reserves all 3 blocks (prompt + first decode step) in initKVBlock.
    auto r2 = scheduler.schedule();
    ASSERT_TRUE(r2.ok());
    EXPECT_EQ(low->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(high->getStatus(), StreamState::WAITING);
    EXPECT_EQ(high->curBlocksNum(), 3);

    // Handoff first token arrives (seq_len 2 -> 3): capacity is already reserved, so high enters RUNNING.
    high->setSeqLength(3);
    auto r3 = scheduler.schedule();
    ASSERT_TRUE(r3.ok());
    EXPECT_EQ(high->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(high->hasError()) << high->statusInfo().ToString();
    EXPECT_TRUE(containsStream(r3->streams, high));
}

TEST_F(PrioritySchedulerTest, TwoFullPoolPdHandoffsCannotDeadlockInWaiting) {
    // 5 blocks -> 4 usable: two 2-token PD Decode waiters each need 3 blocks (prompt + first step).
    // First waiter reserves 3 blocks atomically; second waiter rolls back to 0 blocks and stays WAITING.
    // Once handoff first token arrives, the first waiter immediately forwards without deadlock.
    auto              env = makeEnv(/*block_num=*/5, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/8);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto high = makeDecodeStream(env, /*request_id=*/1801, /*priority=*/90, {1, 2});
    auto low  = makeDecodeStream(env, /*request_id=*/1802, /*priority=*/20, {3, 4});
    ASSERT_TRUE(scheduler.enqueue(high).ok());
    ASSERT_TRUE(scheduler.enqueue(low).ok());
    ASSERT_TRUE(scheduler.schedule().ok());
    EXPECT_EQ(high->curBlocksNum(), 3);
    EXPECT_EQ(low->curBlocksNum(), 0);
    EXPECT_EQ(env.cache_manager->availableBlocksNum(), 1u);

    high->setSeqLength(3);
    auto r2 = scheduler.schedule();
    ASSERT_TRUE(r2.ok());
    EXPECT_TRUE(containsStream(r2->streams, high)) << high->statusInfo().ToString();
    EXPECT_EQ(high->curBlocksNum(), 3);
    EXPECT_EQ(low->getStatus(), StreamState::WAITING);
    EXPECT_FALSE(low->hasError());
}

TEST_F(PrioritySchedulerTest, DecodeGrowthExceedingPoolCapacityDoesNotEvictVictims) {
    // 7 blocks -> 6 usable: low(3) + high(3) = 6. high jumps to seq_len=8 (> 6 usable blocks).
    // incrMalloc classifies this as PERMANENT_RESOURCE_EXHAUSTED, so high fails immediately
    // with MALLOC_FAILED and low must NOT be evicted.
    auto              env = makeEnv(/*block_num=*/7, /*tokens_per_block=*/1, RoleType::DECODE, /*max_batch_size=*/8);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto low  = makeDecodeStream(env, /*request_id=*/1901, /*priority=*/10, {1, 2});
    auto high = makeDecodeStream(env, /*request_id=*/1902, /*priority=*/90, {3, 4});
    advanceDecodeToRunning(scheduler, {low, high});
    ASSERT_EQ(env.cache_manager->availableBlocksNum(), 0u);

    high->setSeqLength(8);
    auto batch = scheduler.schedule();
    ASSERT_TRUE(batch.ok());
    EXPECT_EQ(high->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(high->statusInfo().code(), ErrorCode::MALLOC_FAILED);
    EXPECT_EQ(low->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(low->hasError());
    EXPECT_TRUE(containsStream(batch->streams, low));
}

TEST_F(PrioritySchedulerTest, CrossQueueWaitingPreemptionPicksGloballyLowestPriorityVictim) {
    // Concurrency limit=2: mid(60) is in running_streams_ (chunked prefill) and low(10) is in
    // pending_decode_streams_. When high(90) is blocked by concurrency limit, PriorityScheduler
    // must compare across BOTH queues and preempt low(10), NOT mid(60).
    auto env = makeEnv(/*block_num=*/32, /*tokens_per_block=*/1, RoleType::PDFUSION, /*max_batch_size=*/2);
    PriorityScheduler scheduler(
        env.runtime_config, env.model_config, env.pd_sep_config, env.parallelism_config, env.cache_manager);

    auto mid = makePrefillStream(env, /*request_id=*/2001, /*priority=*/60, {1, 2});
    auto low = makePrefillStream(env, /*request_id=*/2002, /*priority=*/10, {3, 4});
    ASSERT_TRUE(scheduler.enqueue(mid).ok());
    ASSERT_TRUE(scheduler.enqueue(low).ok());
    auto r0 = scheduler.schedule();
    ASSERT_TRUE(r0.ok());
    ASSERT_EQ(scheduler.runningStreamsSize(), 2);

    // Move low(10) into pending_decode_streams_ while mid(60) stays in running_streams_.
    low->setIsContextStream(false);
    for (auto it = scheduler.running_streams_.begin(); it != scheduler.running_streams_.end(); ++it) {
        if (it->get() == low.get()) {
            scheduler.pending_decode_streams_.splice(scheduler.pending_decode_streams_.end(),
                                                     scheduler.running_streams_,
                                                     it);
            break;
        }
    }
    ASSERT_EQ(scheduler.running_streams_.size(), 1u);
    ASSERT_EQ(scheduler.pending_decode_streams_.size(), 1u);

    auto high = makePrefillStream(env, /*request_id=*/2003, /*priority=*/90, {5, 6});
    ASSERT_TRUE(scheduler.enqueue(high).ok());
    auto r1 = scheduler.schedule();
    ASSERT_TRUE(r1.ok());
    EXPECT_EQ(low->statusInfo().code(), ErrorCode::PRIORITY_PREEMPTED);
    EXPECT_FALSE(mid->hasError()) << mid->statusInfo().ToString();
}

TEST_F(PrioritySchedulerTest, MultiPoolIncrMallocPermanentExceedsSecondPoolOnFirstFailure) {
    // Two FULL pools: pool a has 6 usable blocks (7 total), pool b has 5 usable blocks (6 total).
    // Request holds 5 blocks in both pools; peer holds 1 block in pool a (0 free in pool a, 0 free in pool b).
    // Request grows to seq_len=6 (needs 6 blocks in both pools -> exceeds pool b's 5-block total capacity).
    // Even though pool a fails first, incrMalloc must inspect ALL pools and return PERMANENT_RESOURCE_EXHAUSTED
    // on the very first attempt.
    auto        env = makeEnv(7, 1, RoleType::PDFUSION, 8);
    CacheConfig config;
    config.dtype              = DataType::TYPE_FP16;
    config.layer_num          = 2;
    config.seq_size_per_block = 1;
    auto a                    = test::makeMhaSpec("a", 1, config.dtype, 1, 4);
    auto b                    = test::makeMhaSpec("b", 1, config.dtype, 1, 4);
    config.fromGroupedSpecs({a, b}, {{0}, {1}}, {CacheGroupType::FULL, CacheGroupType::FULL}, {"a", "b"});
    config.setGroupBlockLayout({"a", "b"}, {7, 6}, {a->block_size_bytes(), b->block_size_bytes()}, {0, 0});
    env.cache_manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(env.cache_manager->init());
    env.resource_context.cache_manager = env.cache_manager;

    auto req  = makePrefillStream(env, /*request_id=*/2101, /*priority=*/90, {1, 2, 3, 4});
    auto peer = makePrefillStream(env, /*request_id=*/2102, /*priority=*/10, {5});
    ASSERT_TRUE(req->streamCacheResource().initKVBlock().ok());
    ASSERT_TRUE(peer->streamCacheResource().initKVBlock().ok());
    req->setIsContextStream(false);
    req->setSeqLength(6);

    MallocInfo incr_info;
    incr_info.batch_kv_cache_resource      = req->streamCacheResource().batch_kv_cache_resource_;
    incr_info.complete_token_ids           = req->completeTokenIdsPtr();
    incr_info.request_id                   = 2101;
    incr_info.enable_remove_skipped_blocks = true;
    auto res                               = env.cache_manager->malloc(incr_info);
    EXPECT_FALSE(res.success);
    EXPECT_EQ(res.status, MallocStatus::PERMANENT_RESOURCE_EXHAUSTED);

    req->releaseResource();
    peer->releaseResource();
}

TEST_F(PrioritySchedulerTest, DualBeamGrowthExceedingPoolCapacityReturnsPermanentOnFirstFailure) {
    // FULL pool with 6 usable blocks (block_num=7): 2-beam request holds 5 unique blocks (3 shared + 2 private),
    // another request holds the last 1 block (0 free). Both beams need +1 block -> total 7 > 6.
    // incrMalloc must return PERMANENT_RESOURCE_EXHAUSTED on the VERY FIRST attempt.
    auto  env = makeEnv(/*block_num=*/7, /*tokens_per_block=*/1, RoleType::PDFUSION, /*max_batch_size=*/8);
    auto& cm  = *env.cache_manager;
    ASSERT_EQ(cm.availableBlocksNum(), 6u);

    auto other = makePrefillStream(env, /*request_id=*/2201, /*priority=*/20, {1});
    ASSERT_TRUE(other->streamCacheResource().initKVBlock().ok());
    ASSERT_EQ(cm.availableBlocksNum(), 5u);

    auto input                                   = std::make_shared<GenerateInput>();
    input->request_id                            = 2202;
    input->priority                              = 90;
    input->input_ids                             = torch::tensor({2, 3, 4}, torch::kInt32);
    input->generate_config                       = makeConfig(16, /*pd_sep=*/false);
    input->generate_config->num_return_sequences = 2;
    auto beam_stream                             = std::make_shared<NormalGenerateStream>(
        input, env.model_config, env.runtime_config, env.resource_context, nullptr);
    beam_stream->setIsContextStream(false);
    ASSERT_TRUE(beam_stream->streamCacheResource().initKVBlock().ok());
    ASSERT_EQ(cm.availableBlocksNum(), 2u);

    // Grow seq_len from 3 -> 4: allocates 2 private blocks (1 per beam), total 5 unique blocks (0 free).
    beam_stream->setSeqLength(4);
    ASSERT_TRUE(beam_stream->streamCacheResource().incrKVBlock().ok());
    ASSERT_EQ(cm.availableBlocksNum(), 0u);

    // Grow seq_len from 4 -> 5: both beams need +1 block -> total 5 + 2 = 7 > 6 usable blocks.
    // Must classify as PERMANENT_RESOURCE_EXHAUSTED on the very first attempt!
    beam_stream->setSeqLength(5);
    MallocInfo incr_info;
    incr_info.batch_kv_cache_resource      = beam_stream->streamCacheResource().batch_kv_cache_resource_;
    incr_info.complete_token_ids           = beam_stream->completeTokenIdsPtr();
    incr_info.request_id                   = 2202;
    incr_info.enable_remove_skipped_blocks = true;
    auto first_fail                        = cm.malloc(incr_info);
    EXPECT_FALSE(first_fail.success);
    EXPECT_EQ(first_fail.status, MallocStatus::PERMANENT_RESOURCE_EXHAUSTED);
    EXPECT_EQ(cm.availableBlocksNum(), 0u);

    // Also verify StreamCacheResource::incrKVBlock() maps it to non-retryable ResourceExhaustedError.
    auto status = beam_stream->streamCacheResource().incrKVBlock();
    EXPECT_TRUE(absl::IsResourceExhausted(status)) << status;

    beam_stream->releaseResource();
    other->releaseResource();
    EXPECT_EQ(cm.availableBlocksNum(), 6u);
}

}  // namespace rtp_llm
