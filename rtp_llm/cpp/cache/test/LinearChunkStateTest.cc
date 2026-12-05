#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/LinearChunkState.h"

#include <algorithm>
#include <array>
#include <optional>

#include <gtest/gtest.h>

namespace rtp_llm {
namespace {

struct CpuState {
    int64_t ssm = 0;
    int64_t conv = 0;
};

struct CpuBanks {
    std::array<CpuState, 6> data{};
    std::array<bool, 6> used{};
    size_t capacity = 5;
    size_t peak = 0;

    LinearChunkState::Bank allocate() {
        for (size_t i = 0; i < capacity; ++i) {
            if (!used[i]) {
                used[i] = true;
                peak = std::max(peak, live());
                return LinearChunkState::Bank(new int32_t(i), [this](const int32_t* block) {
                    used[*block] = false;
                    delete block;
                });
            }
        }
        return {};
    }

    size_t live() const {
        return std::count(used.begin(), used.end(), true);
    }

    void write(const LinearChunkState::Write& write) {
        auto state = write.read ? data[*write.read] : CpuState{};
        for (size_t i = write.begin; i < write.end; ++i) {
            state.ssm += static_cast<int64_t>(i) + 1;
            state.conv = static_cast<int64_t>(i) * 3;
        }
        data[*write.write] = state;
        if (write.checkpoint) {
            data[*write.checkpoint] = state;
        }
    }
};

TEST(LinearChunkStateTest, FifoTailAdmissionRequiresAnAdvertisedLinearWriter) {
    auto linear = defaultCacheGroupPolicy(CacheGroupType::LINEAR);
    EXPECT_TRUE(linear.requiresFullPromptTailForChunkedReuse());
    linear.private_linear_chunk_state = true;
    EXPECT_TRUE(linear.requiresFullPromptTailForChunkedReuse());

    auto swa = defaultCacheGroupPolicy(CacheGroupType::SWA);
    swa.enable_prefix_reuse = true;
    swa.private_linear_chunk_state = true;  // the LINEAR provider cannot qualify SWA
    EXPECT_TRUE(swa.requiresFullPromptTailForChunkedReuse());
}

TEST(LinearChunkStateTest, LongPromptRollsBackAndSecondRequestRestoresTailCheckpoint) {
    constexpr size_t block_tokens = 128;
    constexpr size_t prompt = 32768;
    CpuBanks banks;
    auto allocate = [&] { return banks.allocate(); };
    auto a = LinearChunkState::create(allocate, block_tokens, 2);
    ASSERT_TRUE(a);

    for (size_t end = block_tokens; end <= prompt; end += block_tokens) {
        const bool publish = end >= prompt - 4 * block_tokens;
        auto pending = a->begin(end, publish);
        ASSERT_TRUE(pending);
        EXPECT_EQ(pending->begin, end - block_tokens);
        EXPECT_FALSE(a->begin(end, publish));
        if (end == 2 * block_tokens) {
            const auto stale = pending->ticket;
            const auto read = pending->read;
            banks.data[*pending->write] = {-1, -1};
            ASSERT_TRUE(a->complete(stale, false, false));
            EXPECT_EQ(a->committedTokens(), block_tokens);
            EXPECT_FALSE(a->checkpointAtOrBefore(end));
            pending = a->begin(end, publish);
            ASSERT_TRUE(pending);
            EXPECT_EQ(pending->read, read);
            EXPECT_FALSE(a->complete(stale, true, true));
        }
        banks.write(*pending);
        ASSERT_TRUE(a->complete(pending->ticket, true, publish));
    }
    ASSERT_EQ(a->committedTokens(), prompt);
    ASSERT_EQ(banks.peak, 5u);  // two working banks, two retained, and one preparing
    EXPECT_FALSE(a->checkpointAtOrBefore(prompt - 2 * block_tokens));
    auto seed = a->checkpointAtOrBefore(prompt);
    ASSERT_TRUE(seed);
    EXPECT_EQ(seed->tokens, prompt);
    EXPECT_EQ(banks.data[*seed->block].ssm, prompt * (prompt + 1) / 2);
    EXPECT_EQ(banks.data[*seed->block].conv, (prompt - 1) * 3);
    a.reset();  // simulates the request releasing its banks while the tree owns the checkpoint
    EXPECT_EQ(banks.live(), 1u);

    banks.capacity = 6;  // the second request also pins one seed from the first
    auto b = LinearChunkState::create(allocate, block_tokens, 2, seed);
    ASSERT_TRUE(b);
    auto suffix = b->begin(prompt + 1, false);
    ASSERT_TRUE(suffix);
    EXPECT_EQ(suffix->read, seed->block);
    EXPECT_NE(suffix->read, suffix->write);
    banks.write(*suffix);
    ASSERT_TRUE(b->complete(suffix->ticket, true, false));
    EXPECT_EQ(b->committedTokens(), prompt + 1);
    EXPECT_EQ(banks.data[*suffix->write].ssm, (prompt + 1) * (prompt + 2) / 2);
}

TEST(LinearChunkStateTest, ShortPromptLongDecodeKeepsAlignedCheckpointCredit) {
    constexpr size_t block = 128;
    constexpr size_t prompt = 64;
    constexpr size_t tail = 2;
    // Sizing the credit from the prompt alone leaves a sub-block prompt with
    // no publication page, so the first decode boundary crossing is lost.
    ASSERT_EQ(LinearChunkState::checkpointLimit(prompt, prompt, block, tail), 0u);
    const auto reachable = LinearChunkState::checkpointLimit(prompt, 4096, block, tail);
    ASSERT_EQ(reachable, tail);

    const auto drive = [&](size_t limit) {
        CpuBanks banks;
        auto state = LinearChunkState::create([&] { return banks.allocate(); }, block, limit);
        EXPECT_TRUE(state);
        if (!state) {
            return std::optional<size_t>{};
        }
        auto prefill = state->begin(prompt, false);
        EXPECT_TRUE(prefill);
        banks.write(*prefill);
        EXPECT_TRUE(state->complete(prefill->ticket, true, false));
        auto decode = state->begin(127, true);
        EXPECT_TRUE(decode);
        banks.write(*decode);
        EXPECT_TRUE(state->complete(decode->ticket, true, false));
        EXPECT_EQ(state->committedTokens(), 127u);
        // Verify proposes 127->131 and the sampler accepts through 128 only.
        auto verify = state->begin(131, true);
        EXPECT_TRUE(verify);
        banks.write(*verify);
        EXPECT_TRUE(state->completeAccepted(verify->ticket, 128, static_cast<bool>(verify->checkpoint)));
        EXPECT_EQ(state->committedTokens(), 128u);
        const auto published = state->checkpointAtOrBefore(131);
        // Release every bank lease before `banks` leaves scope.
        return published ? std::optional<size_t>{published->tokens} : std::optional<size_t>{};
    };

    EXPECT_FALSE(drive(0));  // the reported repro: committed=128, published=0
    const auto published = drive(reachable);
    ASSERT_TRUE(published);
    EXPECT_EQ(*published, 128u);
}

TEST(LinearChunkStateTest, AcceptedReplayCommitsOnlyTheReplayedPrivateBank) {
    CpuBanks bank;
    auto state = LinearChunkState::create([&] { return bank.allocate(); }, 4, 2);
    ASSERT_TRUE(state);
    auto prompt = state->begin(4, true);
    ASSERT_TRUE(prompt);
    bank.write(*prompt);
    ASSERT_TRUE(state->complete(prompt->ticket, true, true));
    const auto seed = state->checkpointAtOrBefore(4);
    ASSERT_TRUE(seed);

    auto verify = state->begin(8, true);
    ASSERT_TRUE(verify);
    bank.write(*verify);
    EXPECT_FALSE(state->completeAccepted(verify->ticket, 9, false));
    ASSERT_TRUE(state->completeAccepted(verify->ticket, 4, false));
    EXPECT_EQ(state->committedTokens(), 4u);

    auto retry = state->begin(8, true);
    ASSERT_TRUE(retry);
    EXPECT_EQ(retry->read, verify->read);
    bank.write(*retry);
    // Replay only two valid KV tokens from the committed bank. The rejected
    // candidate state and its checkpoint must stay unpublished.
    auto replay = *retry;
    replay.end = 6;
    replay.checkpoint.reset();
    bank.write(replay);
    EXPECT_FALSE(state->completeAccepted(retry->ticket, 6, true));
    ASSERT_TRUE(state->completeAccepted(retry->ticket, 6, false));
    EXPECT_EQ(state->committedTokens(), 6u);
    EXPECT_EQ(state->checkpointAtOrBefore(8)->tokens, 4u);
    EXPECT_EQ(bank.data[*seed->block].ssm, 10);

    auto next = state->begin(8, true);
    ASSERT_TRUE(next);
    ASSERT_TRUE(next->read);
    EXPECT_EQ(next->read, retry->write);
    EXPECT_EQ(bank.data[*next->read].ssm, 21);
    EXPECT_EQ(bank.data[*next->read].conv, 15);
    bank.write(*next);
    EXPECT_TRUE(state->completeAccepted(next->ticket, 8, true));
    EXPECT_EQ(state->checkpointAtOrBefore(8)->tokens, 8u);
    EXPECT_EQ(bank.peak, 5u);
}

TEST(LinearChunkStateTest, BankAllocationRollsBackAndCheckpointPressureDoesNotBlockProgress) {
    CpuBanks banks;
    std::array<LinearChunkState::Bank, 5> other;
    for (auto& bank : other) {
        bank = banks.allocate();
    }
    auto allocate = [&] { return banks.allocate(); };
    EXPECT_FALSE(LinearChunkState::create(allocate, 128, 2));
    EXPECT_EQ(banks.live(), 5u);

    other[0].reset();
    other[1].reset();
    EXPECT_FALSE(LinearChunkState::create(allocate, 128, 2));  // work fits, publication credit does not
    EXPECT_EQ(banks.live(), 3u);
    other[2].reset();
    other[3].reset();
    EXPECT_FALSE(LinearChunkState::create(allocate, 128, 2));  // four free pages still do not cover publication
    EXPECT_EQ(banks.live(), 1u);
    other[4].reset();

    auto state = LinearChunkState::create(allocate, 128, 2);
    ASSERT_TRUE(state);
    EXPECT_EQ(banks.live(), banks.capacity);
    for (size_t end = 128; end <= 512; end += 128) {
        auto step = state->begin(end, true);
        ASSERT_TRUE(step);
        ASSERT_TRUE(step->checkpoint);
        banks.write(*step);
        ASSERT_TRUE(state->complete(step->ticket, true, true));
        EXPECT_EQ(state->committedTokens(), end);
        EXPECT_EQ(state->checkpointAtOrBefore(end)->tokens, end);
        EXPECT_EQ(banks.live(), banks.capacity);
    }
}

}  // namespace
}  // namespace rtp_llm
