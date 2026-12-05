#include <gtest/gtest.h>
#include <stdexcept>
#include <optional>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/normal_engine/ForwardCacheCompletion.h"
#include "rtp_llm/cpp/normal_engine/QsaRowSettlement.h"

namespace rtp_llm {
namespace {

TEST(ForwardCacheCompletionTest, FailedFenceThrowsOnceAndQuarantinesOwners) {
    ForwardCacheQuarantine quarantine;
    int attempts = 0;
    auto owner = std::make_shared<int>(23);
    const std::weak_ptr<int> observed = owner;
    std::vector<std::shared_ptr<const ServingPrefix>> prefixes{{owner, nullptr}};
    owner.reset();
    EXPECT_THROW({
        ForwardCacheCompletion completion(prefixes, [&] {
            ++attempts;
            throw std::runtime_error("forward fence failed");
        }, quarantine);
        prefixes.clear();
        completion.finish(true);
    }, std::runtime_error);
    EXPECT_EQ(attempts, 1);
    EXPECT_FALSE(observed.expired());
    quarantine.releaseAfterDeviceQuiescence();
    EXPECT_TRUE(observed.expired());
}

TEST(ForwardCacheCompletionTest, FailureDuringUnwindingDoesNotReplaceOriginalError) {
    ForwardCacheQuarantine quarantine;
    int attempts = 0;
    auto owner = std::make_shared<int>(23);
    const std::weak_ptr<int> observed = owner;
    EXPECT_THROW({
        ForwardCacheCompletion completion({{owner, nullptr}}, [&] {
            ++attempts;
            throw std::runtime_error("forward fence failed");
        }, quarantine);
        owner.reset();
        throw std::logic_error("model failed");
    }, std::logic_error);
    EXPECT_EQ(attempts, 1);
    EXPECT_FALSE(observed.expired());
    quarantine.releaseAfterDeviceQuiescence();
    EXPECT_TRUE(observed.expired());
}

TEST(ForwardCacheCompletionTest, AcceptedFrontiersSettleTogetherAfterFence) {
    int32_t allocations = 0;
    const auto allocate = [&]() { return std::make_shared<const int32_t>(++allocations); };
    std::shared_ptr<LinearChunkState> full = LinearChunkState::create(allocate, 4, 0);
    std::shared_ptr<LinearChunkState> partial = LinearChunkState::create(allocate, 4, 0);
    std::shared_ptr<LinearChunkState> reject = LinearChunkState::create(allocate, 4, 0);
    ForwardCacheQuarantine quarantine;
    int fences = 0;
    auto stage = [&](ForwardCacheCompletion& completion) {
        size_t row = 0;
        for (const auto& state : {full, partial, reject}) {
            auto write = state->begin(4, false);
            ASSERT_TRUE(write);
            completion.owners().chunks.emplace_back(state, *write, row++, "linear");
        }
    };
    {
        ForwardCacheCompletion completion({}, [&] { ++fences; }, quarantine);
        stage(completion);
        int32_t invalid[] = {4, 5, 0};
        EXPECT_FALSE(completion.setAccepted(invalid, 3));
        int32_t valid[] = {4, 2, 0};
        ASSERT_TRUE(completion.setAccepted(valid, 3));
        completion.fence();
        EXPECT_EQ(full->committedTokens(), 0);
        EXPECT_EQ(partial->committedTokens(), 0);
        // The Main seal failed after the producer fence. None of the banks
        // can become the next round's seed.
        completion.finish(false);
    }
    {
        ForwardCacheCompletion completion({}, [&] { ++fences; }, quarantine);
        stage(completion);
        int32_t counts[] = {4, 2, 0};
        ASSERT_TRUE(completion.setAccepted(counts, 3));
        completion.finish(true);
    }
    EXPECT_EQ(fences, 2);
    EXPECT_EQ(allocations, 6);
    EXPECT_EQ(full->committedTokens(), 4);
    EXPECT_EQ(partial->committedTokens(), 2);
    EXPECT_EQ(reject->committedTokens(), 0);
}

TEST(ForwardCacheCompletionTest, AlignedPartialAcceptancePublishesItsCheckpoint) {
    int32_t id = 0;
    std::shared_ptr<LinearChunkState> state = LinearChunkState::create(
        [&] { return std::make_shared<const int32_t>(++id); }, 4, 1);
    auto write = state->begin(6, true);
    ASSERT_TRUE(write && write->checkpoint);
    ForwardCacheQuarantine quarantine;
    ForwardCacheCompletion completion({}, [] {}, quarantine);
    auto& chunk = completion.owners().chunks.emplace_back(state, *write);
    const int32_t count = 4;
    ASSERT_TRUE(completion.setAccepted(&count, 1));
    chunk.checkpoint_ready = true;
    completion.finish(true);
    ASSERT_EQ(state->committedTokens(), 4u);
    const auto checkpoint = state->checkpointAtOrBefore(6);
    ASSERT_TRUE(checkpoint);
    EXPECT_EQ(checkpoint->tokens, 4u);
    EXPECT_EQ(checkpoint->block, write->checkpoint);
}

TEST(ForwardCacheCompletionTest, ValidSiblingRowsMatchTheAllValidBaseline) {
    // Three requests share one batch. The staged Main seal of row 1 fails,
    // which must leave rows 0 and 2 exactly where an all-valid batch does.
    const auto run = [](bool fail_second_seal) {
        int32_t id = 0;
        std::vector<std::shared_ptr<LinearChunkState>> states;
        for (int row = 0; row < 3; ++row) {
            states.push_back(LinearChunkState::create([&] { return std::make_shared<const int32_t>(++id); }, 4, 1));
        }
        ForwardCacheQuarantine quarantine;
        ForwardCacheCompletion completion({}, [] {}, quarantine);
        for (size_t row = 0; row < states.size(); ++row) {
            auto write = states[row]->begin(8, true);
            EXPECT_TRUE(write && write->checkpoint);
            auto& chunk = completion.owners().chunks.emplace_back(states[row], *write, row, "linear");
            chunk.checkpoint_stride = 4;
        }
        const int32_t counts[] = {4, 4, 4};
        EXPECT_TRUE(completion.setAccepted(counts, 3));
        QsaRowSettlement settlement(3);
        for (auto& chunk : completion.owners().chunks) {
            chunk.checkpoint_ready = true;
        }
        // Stage all three seals, then publish; only row 1's staging fails.
        if (fail_second_seal) {
            settlement.failRequest(QsaRequestRows{1, 1});
        }
        completion.finishRows([&](size_t row) { return settlement.rowCommitted(row); });
        std::vector<std::pair<size_t, size_t>> frontiers;
        for (const auto& state : states) {
            const auto checkpoint = state->checkpointAtOrBefore(8);
            frontiers.emplace_back(state->committedTokens(), checkpoint ? checkpoint->tokens : 0);
        }
        return frontiers;
    };

    const auto baseline = run(false);
    const auto mixed    = run(true);
    ASSERT_EQ(baseline.size(), 3u);
    EXPECT_EQ(baseline[0], std::make_pair(size_t{4}, size_t{4}));
    EXPECT_EQ(mixed[0], baseline[0]);
    EXPECT_EQ(mixed[2], baseline[2]);
    // The failed row keeps its old frontier and publishes nothing.
    EXPECT_EQ(mixed[1], std::make_pair(size_t{0}, size_t{0}));
}

TEST(ForwardCacheCompletionTest, StickyRowVerdictsSurviveEveryPhase) {
    QsaRowSettlement settlement(4);
    const int32_t    verify[] = {0, 3, 0, 0};
    settlement.absorb(verify, 4);
    const int32_t commit[] = {0, 0, 0, 2};
    settlement.absorb(commit, 4);
    EXPECT_TRUE(settlement.rowCommitted(0));
    EXPECT_FALSE(settlement.rowCommitted(1));  // still failed after a clean phase
    EXPECT_TRUE(settlement.rowCommitted(2));
    EXPECT_FALSE(settlement.rowCommitted(3));
    EXPECT_TRUE(settlement.anyRowCommitted());
    // A beam request spanning rows 2 and 3 cannot publish on a half-valid set.
    EXPECT_TRUE(settlement.requestClean(QsaRequestRows{0, 1}));
    EXPECT_FALSE(settlement.requestClean(QsaRequestRows{2, 2}));
    EXPECT_FALSE(settlement.requestClean(QsaRequestRows{3, 2}));  // out of range
    settlement.failRequest(QsaRequestRows{0, 4});
    EXPECT_FALSE(settlement.anyRowCommitted());
}

// Mirrors the executor's order: fence the producer, stage every seal, publish,
// then settle each row. The publisher stands in for the Coordinator's staged
// commit so the ordering contract itself is under test.
struct SealOrderHarness {
    ForwardCacheQuarantine quarantine;
    int                    fences       = 0;
    int                    copies       = 0;
    int                    staged       = 0;
    int                    published    = 0;
    bool                   fence_throws = false;
    bool                   copy_throws  = false;
    std::shared_ptr<LinearChunkState> state;
    std::optional<LinearChunkState::Write> write;

    void run(size_t rows, const std::vector<int32_t>& row_errors) {
        ForwardCacheCompletion completion({}, [&] {
            ++fences;
            if (fence_throws) {
                throw std::runtime_error("producer fence lost");
            }
        }, quarantine);
        (void)completion.owners();
        if (state) {
            write = state->begin(4, true);
            completion.owners().chunks.emplace_back(state, *write, 0, "linear");
        }
        QsaRowSettlement settlement(rows);
        if (!row_errors.empty()) {
            settlement.absorb(row_errors.data(), row_errors.size());
        }
        // The private LINEAR checkpoint copy is enqueued before the fence and
        // before any Main publication, so a throwing copy or workspace
        // allocation cannot leave a published Main snapshot behind.
        ++copies;
        if (copy_throws) {
            throw std::runtime_error("checkpoint copy workspace allocation failed");
        }
        completion.fence();
        for (size_t row = 0; row < rows; ++row) {
            if (settlement.rowCommitted(row)) {
                ++staged;
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            if (settlement.rowCommitted(row)) {
                ++published;
            }
        }
        completion.finishRows([&](size_t row) { return settlement.rowCommitted(row); });
    }
};

TEST(ForwardCacheCompletionTest, LostProducerFenceLeavesMainUnpublished) {
    SealOrderHarness harness;
    harness.fence_throws = true;
    EXPECT_THROW(harness.run(2, {0, 0}), std::runtime_error);
    EXPECT_EQ(harness.fences, 1);
    // Nothing was staged or published: the throw precedes both, so no Main
    // snapshot can survive a fence this forward never completed.
    EXPECT_EQ(harness.staged, 0);
    EXPECT_EQ(harness.published, 0);
    harness.quarantine.releaseAfterDeviceQuiescence();

    SealOrderHarness ok;
    ok.run(2, {0, 0});
    EXPECT_EQ(ok.fences, 1);
    EXPECT_EQ(ok.staged, 2);
    EXPECT_EQ(ok.published, 2);
}

TEST(ForwardCacheCompletionTest, FailedCheckpointCopyLeavesMainUnpublished) {
    int32_t id = 0;
    SealOrderHarness harness;
    harness.state = LinearChunkState::create(
        [&] { return std::make_shared<const int32_t>(++id); }, 4, 1);
    ASSERT_TRUE(harness.state);
    harness.copy_throws = true;
    EXPECT_THROW(harness.run(1, {0}), std::runtime_error);
    // The copy is attempted before the fence, so the throw precedes every
    // staged seal and every publication.
    EXPECT_EQ(harness.copies, 1);
    EXPECT_EQ(harness.staged, 0);
    EXPECT_EQ(harness.published, 0);
    // Unwinding settles the owners with success=false, so the bank never
    // advanced, no checkpoint was published, and the ticket is free again.
    EXPECT_EQ(harness.state->committedTokens(), 0u);
    EXPECT_FALSE(harness.state->checkpointAtOrBefore(4));
    auto retry = harness.state->begin(4, true);
    ASSERT_TRUE(retry);
    EXPECT_EQ(retry->begin, 0u);
    ASSERT_TRUE(retry->checkpoint);  // the publication credit came back too
    harness.quarantine.releaseAfterDeviceQuiescence();
}

TEST(ForwardCacheCompletionTest, SettlementIsSymmetricAcrossTpRanks) {
    // Only TP rank 0 schedules streams, so a peer rank reaches settlement with
    // zero rows and no owners. Settlement must therefore be collective-free:
    // the Host write itself is coordinated by BlockTransferDispatcher. A rank
    // that fences or reduces only when it happens to own rows would hang.
    SealOrderHarness root;
    root.run(3, {0, 2, 0});
    EXPECT_EQ(root.fences, 1);
    EXPECT_EQ(root.published, 2);  // row 1 failed, siblings published

    SealOrderHarness peer;
    peer.run(0, {});
    EXPECT_EQ(peer.fences, 1);  // same call count, no row-count dependence
    EXPECT_EQ(peer.staged, 0);
    EXPECT_EQ(peer.published, 0);

    // An all-bad rank still settles every row rather than taking a shortcut
    // that its peers would not take.
    SealOrderHarness all_bad;
    all_bad.run(3, {1, 1, 1});
    EXPECT_EQ(all_bad.fences, 1);
    EXPECT_EQ(all_bad.published, 0);
    QsaRowSettlement settlement(3);
    const int32_t    errors[] = {1, 1, 1};
    settlement.absorb(errors, 3);
    EXPECT_FALSE(settlement.anyRowCommitted());
}

}  // namespace
}  // namespace rtp_llm
