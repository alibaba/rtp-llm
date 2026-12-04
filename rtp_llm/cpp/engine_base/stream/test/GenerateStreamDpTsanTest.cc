#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include "absl/status/status.h"
#include "autil/EnvUtil.h"
#include "gtest/gtest.h"
#include "torch/all.h"

#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

class GenerateStreamDpTsanTest: public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        rtp_llm::initLogger();
    }
};

TEST_F(GenerateStreamDpTsanTest, ConcurrentDpRankLifecycleUnderStreamAsync) {
    autil::EnvGuard stream_async_guard("RTP_LLM_STREAM_ASYNC", "1");

    // 64 blocks -> 63 usable, dp_size = 4 -> ppr = 15 (rank 0 = 14 blocks, ranks 1..3 = 15 blocks).
    auto cache_config = test::makeSimpleMhaCacheConfig(
        /*layer_num=*/1, /*block_num=*/64, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    ParallelismConfig parallelism;
    parallelism.world_size = 1;
    parallelism.dp_size    = 4;
    auto dp_manager =
        std::make_shared<KVCacheManager>(cache_config, false, nullptr, KVCacheConfig{}, parallelism);
    ASSERT_TRUE(dp_manager->init());
    auto pool = dp_manager->coordinator_manager_->groupBlockPools().front();
    ASSERT_EQ(pool->numDpRanks(), 4u);

    constexpr int kNumStreams   = 200;
    constexpr int kNumWorkers   = 3;
    std::mutex              q_mutex;
    std::condition_variable q_cv;
    std::queue<GenerateStreamPtr> work_queue;
    bool                    scheduler_done = false;
    std::atomic<int>        cross_rank_violations{0};
    std::atomic<int>        unexpected_errors{0};
    std::atomic<int>        admitted_count{0};

    auto make_dp_stream = [&](int idx) {
        ResourceContext rc;
        rc.cache_manager = dp_manager;
        rc.reuse_cache   = (idx % 2 == 0);
        rc.role_type     = RoleType::PDFUSION;

        ModelConfig model_cfg;
        model_cfg.max_seq_len = 2048;
        RuntimeConfig runtime_cfg;

        auto gen_input                = std::make_shared<GenerateInput>();
        auto gen_cfg                  = std::make_shared<GenerateConfig>();
        gen_input->request_id         = idx + 1;
        gen_cfg->reuse_cache          = (idx % 2 == 0);
        gen_cfg->num_return_sequences = 1;
        gen_input->input_ids          = torch::tensor(
            std::vector<int32_t>{1 + (idx % 7), 2 + (idx % 7), 3 + (idx % 7), 4 + (idx % 7)}, torch::kInt32);
        gen_input->generate_config = gen_cfg;
        auto stream =
            std::make_shared<NormalGenerateStream>(gen_input, model_cfg, runtime_cfg, rc, nullptr);
        if (idx % 3 == 0) {
            stream->setEligibleDpRankMask(1ULL << (idx % 4));
        } else {
            stream->setEligibleDpRankMask(0xFULL);
        }
        return stream;
    };

    auto check_stream_blocks_in_rank = [&](const GenerateStreamPtr& stream) {
        const int rank = stream->dpRank();
        if (rank < 0 || rank >= 4) {
            ++cross_rank_violations;
            return;
        }
        for (const auto b : stream->streamCacheResource().kvCache().blocks(0, "default")) {
            if (!isNullBlockIdx(b) && pool->blockToRank(b) != static_cast<size_t>(rank)) {
                ++cross_rank_violations;
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(kNumWorkers);
    for (int w = 0; w < kNumWorkers; ++w) {
        workers.emplace_back([&]() {
            while (true) {
                GenerateStreamPtr stream;
                {
                    std::unique_lock<std::mutex> lock(q_mutex);
                    q_cv.wait(lock, [&]() { return !work_queue.empty() || scheduler_done; });
                    if (work_queue.empty()) {
                        return;
                    }
                    stream = std::move(work_queue.front());
                    work_queue.pop();
                }

                // Concurrent decode incremental alloc + done/release under IBlockPool::mutex_.
                if (!stream->isFinished()) {
                    stream->setIsContextStream(false);
                    stream->setSeqLength(6);
                    auto incr_err = stream->streamCacheResource().incrKVBlock();
                    if (incr_err.ok()) {
                        check_stream_blocks_in_rank(stream);
                    } else if (!absl::IsInternal(incr_err)) {
                        ++unexpected_errors;
                    }
                    stream->reportEvent(StreamEvents::GenerateDone);
                    stream->moveToNext();
                }
                // Drops pending async bookkeeping -> releases KV resource concurrently with scheduler thread.
                stream->decPendingAsyncBookkeepingAndMaybeRelease();
            }
        });
    }

    std::thread scheduler_thread([&]() {
        for (int i = 0; i < kNumStreams; ++i) {
            auto stream = make_dp_stream(i);
            stream->reportEvent(StreamEvents::CanRun);
            auto state = StreamState::WAITING;
            for (int retry = 0; retry < 50; ++retry) {
                state = stream->moveToNext();
                if (state != StreamState::WAITING) {
                    break;
                }
                std::this_thread::yield();
            }
            if (state == StreamState::RUNNING) {
                ++admitted_count;
                check_stream_blocks_in_rank(stream);
                stream->incPendingAsyncBookkeeping();
                if (i % 4 == 0) {
                    // Mark GenerateDone on scheduler thread while async bookkeeping is held,
                    // forcing worker decPendingAsyncBookkeepingAndMaybeRelease() to run deferred releaseResource().
                    stream->reportEvent(StreamEvents::GenerateDone);
                    stream->moveToNext();
                }
                {
                    std::lock_guard<std::mutex> lock(q_mutex);
                    work_queue.push(std::move(stream));
                }
                q_cv.notify_one();
            } else {
                // Retry exhaustion / error rollback must leave dpRank reset to -1.
                if (stream->dpRank() != -1) {
                    ++cross_rank_violations;
                }
            }
        }
        {
            std::lock_guard<std::mutex> lock(q_mutex);
            scheduler_done = true;
        }
        q_cv.notify_all();
    });

    scheduler_thread.join();
    for (auto& worker : workers) {
        worker.join();
    }

    EXPECT_GT(admitted_count.load(), 0);
    EXPECT_EQ(cross_rank_violations.load(), 0);
    EXPECT_EQ(unexpected_errors.load(), 0);
    EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::LOAD), 0u);
    EXPECT_EQ(pool->referencedBlocksNum(BlockTreeRefType::EVICT), 0u);
    for (size_t r = 0; r < 4; ++r) {
        EXPECT_EQ(pool->availableBlocksNumForRank(r), pool->totalBlocksNumForRank(r)) << "rank=" << r;
    }
}

}  // namespace rtp_llm
