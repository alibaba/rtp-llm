#include "rtp_llm/models_py/bindings/cuda/kernels/dspark_ngram.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <utility>

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

namespace rtp_llm {
namespace {

auto cudaInts() {
    return at::TensorOptions().device(at::kCUDA).dtype(at::kInt);
}

at::Tensor deviceTokens(const std::vector<int>& values) {
    return at::tensor(values, at::TensorOptions().dtype(at::kInt)).to(at::kCUDA);
}

struct Arena {
    explicit Arena(int slots):
        pool(makeDSparkNgramPool(slots, cudaInts())), scratch(makeDSparkNgramSeedScratch(cudaInts())) {}
    void seed(int slot, const std::vector<int>& prefix, int limit = INT_MAX) {
        seedDSparkNgramSlot(pool, slot, deviceTokens(prefix), prefix.size(), scratch, limit);
    }
    at::Tensor pool, scratch;
};

struct Tail {
    Tail(int rows, int width):
        ids(at::empty({rows, width}, cudaInts())),
        lengths(at::empty({rows}, cudaInts())),
        rates(at::empty({rows, width}, cudaInts().dtype(at::kFloat))) {}
    at::Tensor ids;
    at::Tensor lengths;
    at::Tensor rates;
};

// Independent of the hash table: enumerate every matching successor in committed order.
std::pair<int, float> scanHistory(const std::vector<int>& history, const std::vector<int>& context) {
    for (int n : {12, 8, 6, 5}) {
        if (static_cast<int>(context.size()) < n)
            continue;
        int  hits = 0, latest = -1;
        bool branched = false;
        for (int pos = n; pos < static_cast<int>(history.size()); ++pos) {
            if (std::equal(context.end() - n, context.end(), history.begin() + pos - n)) {
                branched |= hits > 0 && history[latest] != history[pos];
                latest = pos;
                ++hits;
            }
        }
        if (hits == 0 || branched)
            continue;
        int match = n;
        while (match < std::min<int>({32, latest, static_cast<int>(context.size())})
               && history[latest - match - 1] == context[context.size() - match - 1])
            ++match;
        if (match >= 8 || (hits == 1 && match >= 6))
            return {history[latest], 0.9125f};
        if (match == 7 || (hits == 1 && match == 5))
            return {history[latest], 0.7908f};
    }
    return {-1, 0.0f};
}

TEST(DSparkNgramTest, ReorderedAcceptedPacketsMatchAFullCpuSuffixScan) {
    constexpr int                 batch = 4, tail = 3;
    Arena                         arena(batch);
    Tail                          output(batch, tail);
    std::mt19937                  rng(812);
    std::vector<std::vector<int>> histories(batch);
    std::vector<int>              slots{0, 1, 2, 3};
    for (int slot : slots) {
        auto& h = histories[slot];
        for (int i = 0; i < 96; ++i)
            h.push_back(i % 16 < 8 ? i % 16 : 8 + rng() % 21);
        arena.seed(slot, h);
    }
    int total_hits = 0;
    for (int round = 0; round < 32; ++round) {
        SCOPED_TRACE(round);
        std::rotate(slots.begin(), slots.begin() + 1, slots.end());
        std::vector<int>   neural, packets, packet_lengths, ids(batch * tail), lengths(batch);
        std::vector<float> rates(batch * tail);
        for (int row = 0; row < batch; ++row) {
            auto&            h   = histories[slots[row]];
            const int        pos = (row + round) % 4 == 0 ? 0 : rng() % (h.size() - 7);
            std::vector<int> proposal(h.begin() + pos, h.begin() + pos + 5);
            if ((round + row) % 5 == 0)
                proposal.back() = 2000;  // guaranteed miss
            neural.insert(neural.end(), proposal.begin(), proposal.end());
            std::vector<int> context = h;
            context.insert(context.end(), proposal.begin(), proposal.end());
            for (int step = 0; step < tail; ++step) {
                auto [id, rate] = scanHistory(h, context);
                if (id < 0)
                    break;
                ids[row * tail + step]   = id;
                rates[row * tail + step] = rate;
                ++lengths[row];
                ++total_hits;
                context.push_back(id);
            }
            // Include the target correction; remaining packet columns are padding.
            int keep = 1 + rng() % 5;
            packet_lengths.push_back(keep);
            for (int i = 0; i < 5; ++i) {
                int token = i == keep - 1 ? static_cast<int>(rng() % 29) : proposal[i];
                packets.push_back(i < keep ? token : 2100);
                if (i < keep)
                    h.push_back(token);
            }
        }
        auto route = deviceTokens(slots);
        extendDSparkNgramTail(
            arena.pool, route, deviceTokens(neural).reshape({batch, 5}), output.ids, output.lengths, output.rates);
        ASSERT_TRUE(output.ids.equal(deviceTokens(ids).reshape({batch, tail})));
        ASSERT_TRUE(output.lengths.equal(deviceTokens(lengths)));
        ASSERT_TRUE(output.rates.cpu().equal(at::tensor(rates).reshape({batch, tail})));
        appendDSparkNgramHistory(
            arena.pool, route, deviceTokens(packets).reshape({batch, 5}), deviceTokens(packet_lengths));
    }
    EXPECT_GT(total_hits, batch * tail);
}

TEST(DSparkNgramTest, StrongAndPartialHitsRemainRequestOwnedAcrossReorderAndPadding) {
    Arena arena(4);
    arena.seed(0, {1, 2, 3, 4, 5, 6, 7, 8, 41, 42, 43, 99, 1, 2, 3});
    arena.seed(1, {1, 2, 3, 4, 5, 6, 7, 8, 51, 52, 53, 99, 1, 2, 3});
    arena.seed(2, {4, 5, 6, 7, 8, 61});
    arena.seed(3, {4, 5, 6, 7, 8, 71, 4, 5, 6, 7, 8, 72});
    auto neural = deviceTokens({4, 5, 6, 7, 8}).reshape({1, 5}).to(at::kLong).expand({5, 5});
    Tail out(5, 3);
    extendDSparkNgramTail(arena.pool, deviceTokens({0, 1, -1, 2, 3}), neural, out.ids, out.lengths, out.rates);
    EXPECT_TRUE(out.lengths.equal(deviceTokens({3, 3, 0, 1, 0})));
    EXPECT_TRUE(out.ids.equal(deviceTokens({41, 42, 43, 51, 52, 53, 0, 0, 0, 61, 0, 0, 0, 0, 0}).reshape({5, 3})));
    EXPECT_TRUE(out.rates[0].equal(at::full({3}, 0.9125f, out.rates.options())));
    EXPECT_EQ(out.rates[3][0].item<float>(), 0.7908f);
    EXPECT_EQ(out.rates[3][1].item<float>(), 0.0f);
    Tail reordered(3, 2);
    extendDSparkNgramTail(arena.pool,
                          deviceTokens({1, -1, 0}),
                          neural.narrow(0, 0, 3),
                          reordered.ids,
                          reordered.lengths,
                          reordered.rates);
    EXPECT_TRUE(reordered.ids.equal(deviceTokens({51, 52, 0, 0, 41, 42}).reshape({3, 2})));
    EXPECT_TRUE(reordered.lengths.equal(deviceTokens({2, 0, 2})));
}

TEST(DSparkNgramTest, RepeatedSuffixRequiresStrongEvidenceAndBranchesReject) {
    const auto neural = deviceTokens({4, 5, 6, 7, 8}).reshape({1, 5}).expand({4, 5});
    // Same five-token key and same successor occurs twice. Its longer left context decides
    // whether this is a strong, weak or inadmissible match. A separate conflicting successor
    // permanently disqualifies that order even after observing the original token again.
    const std::vector<int> common{1, 2, 3, 4, 5, 6, 7, 8, 41, 90, 1, 2, 3, 4, 5, 6, 7, 8, 41, 91};
    Arena                  arena(4);
    auto                   make = [&](int slot, std::vector<int> end) {
        auto p = common;
        p.insert(p.end(), end.begin(), end.end());
        arena.seed(slot, p);
    };
    make(0, {1, 2, 3});
    make(1, {92, 2, 3});
    make(2, {92, 3});
    make(3, {1, 2, 3, 4, 5, 6, 7, 8, 42, 91, 1, 2, 3});
    Tail out(4, 2);
    extendDSparkNgramTail(arena.pool, deviceTokens({0, 1, 2, 3}), neural, out.ids, out.lengths, out.rates);
    EXPECT_TRUE(out.ids.select(1, 0).equal(deviceTokens({41, 41, 0, 0})));
    EXPECT_TRUE(out.rates.select(1, 0).cpu().equal(at::tensor({0.9125f, 0.7908f, 0.0f, 0.0f})));
}

TEST(DSparkNgramTest, AppendedCommittedTokensIncludeCorrectionAndBonusWithoutReadingPadding) {
    Arena arena(2);
    arena.seed(0, {1, 2, 3, 4, 5}, 6);
    arena.seed(1, {1, 2, 3, 4});
    appendDSparkNgramAnchor(arena.pool, 1, 5);
    auto neural  = deviceTokens({1, 2, 3, 4, 5}).reshape({1, 5}).expand({3, 5});
    auto accepts = deviceTokens({71, 72, 73, 999, 81, 82, 83, 998, 90, 91, 92, 997}).reshape({3, 4});
    appendDSparkNgramHistory(arena.pool, deviceTokens({1, 0, -1}), accepts, deviceTokens({3, 3, 4}));
    Tail       out(3, 3);
    const auto slots = deviceTokens({0, 1, -1});
    extendDSparkNgramTail(arena.pool, slots, neural, out.ids, out.lengths, out.rates);
    EXPECT_TRUE(out.ids.equal(deviceTokens({81, 0, 0, 71, 72, 73, 0, 0, 0}).reshape({3, 3})));
    EXPECT_TRUE(out.lengths.equal(deviceTokens({1, 3, 0})));
    appendDSparkNgramAnchor(arena.pool, 0, 999);
    EXPECT_EQ(arena.pool[0][0].item<int>(), 6);
    arena.seed(1, {1, 2, 3, 4, 5, 91, 92, 93});
    extendDSparkNgramTail(arena.pool, slots, neural, out.ids, out.lengths, out.rates);
    EXPECT_TRUE(out.ids.equal(deviceTokens({81, 0, 0, 91, 92, 93, 0, 0, 0}).reshape({3, 3})));
}

TEST(DSparkNgramTest, PinnedSuffixCrossesRingBoundaryAndDropsOlderPromptTokens) {
    const auto                       stream = c10::cuda::getStreamFromPool();
    const c10::cuda::CUDAStreamGuard guard(stream);
    Arena                            arena(1);
    constexpr int                    length = 150000, boundary = kDSparkNgramRingTokens;
    std::vector<int>                 values(length + 2);
    std::iota(values.begin(), values.end(), 1000);
    const std::vector<int> old{11, 12, 13, 14, 15, 700}, current{21, 22, 23, 24, 25, 41, 42, 43};
    std::copy(old.begin(), old.end(), values.begin() + 25);
    std::copy(current.begin(), current.end(), values.begin() + 1 + boundary - 3);
    const auto pageable = at::tensor(values, at::kInt);
    EXPECT_THROW(seedDSparkNgramSlot(arena.pool, 0, pageable.narrow(0, 1, length), length, arena.scratch), c10::Error);
    {
        const auto pinned = pageable.pin_memory();
        seedDSparkNgramSlot(arena.pool, 0, pinned.narrow(0, 1, length), length, arena.scratch);
    }
    // Drop the offset pinned source immediately, and pressure the pinned allocator before reading back.
    auto reused = at::empty(pageable.sizes(), pageable.options().pinned_memory(true));
    reused.fill_(77);
    auto neural = deviceTokens({11, 12, 13, 14, 15, 21, 22, 23, 24, 25}).reshape({2, 5});
    Tail out(2, 3);
    extendDSparkNgramTail(arena.pool, deviceTokens({0, 0}), neural, out.ids, out.lengths, out.rates);
    EXPECT_TRUE(out.ids.equal(deviceTokens({0, 0, 0, 41, 42, 43}).reshape({2, 3})));
    EXPECT_TRUE(out.lengths.equal(deviceTokens({0, 3})));
    EXPECT_EQ(arena.pool[0][1].item<int>(), length - kDSparkNgramSeedTokens);
}

TEST(DSparkNgramTest, ExpiredPositionsMissBeforePhysicalTokensAreOverwritten) {
    Arena            arena(1);
    constexpr int    seed = kDSparkNgramSeedTokens, end = kDSparkNgramRingTokens + 50;
    std::vector<int> prompt(seed);
    std::iota(prompt.begin(), prompt.end(), 1000);
    const std::vector<int> seq{1, 2, 3, 4, 5, 42};
    std::copy(seq.begin(), seq.end(), prompt.begin() + 59);
    arena.seed(0, prompt);
    auto slots = deviceTokens({0}), neural = deviceTokens({1, 2, 3, 4, 5}).reshape({1, 5});
    Tail out(1, 2);
    extendDSparkNgramTail(arena.pool, slots, neural, out.ids, out.lengths, out.rates);
    EXPECT_EQ(out.ids[0][0].item<int>(), 42);
    const auto tokens = at::full({1, 9}, 13, cudaInts()), nine = deviceTokens({9});
    for (int step = 0; step < (end - seed) / 9; ++step) {
        appendDSparkNgramHistory(arena.pool, slots, tokens, nine);
    }
    appendDSparkNgramHistory(arena.pool, slots, tokens, deviceTokens({(end - seed) % 9}));
    extendDSparkNgramTail(arena.pool, slots, neural, out.ids, out.lengths, out.rates);
    EXPECT_EQ(arena.pool[0][0].item<int>(), end);
    EXPECT_EQ(out.lengths.item<int>(), 0);
    appendDSparkNgramHistory(arena.pool, slots, deviceTokens({1, 2, 3, 4, 5, 55}).reshape({1, 6}), deviceTokens({6}));
    extendDSparkNgramTail(arena.pool, slots, neural, out.ids, out.lengths, out.rates);
    EXPECT_EQ(out.ids[0][0].item<int>(), 55);
}

TEST(DSparkNgramTest, CollisionsRetainMostRecentWaysAndForgottenBranchesNeverBecomeUnique) {
    auto setIndex = [](const std::vector<int>& key) {
        uint32_t hash = 2166136261u;
        for (int token : key) {
            hash = (hash ^ static_cast<uint32_t>(token)) * 16777619u;
        }
        hash ^= hash >> 16;
        return hash & (kDSparkNgramRingTokens / 8 - 1);
    };
    std::vector<std::vector<int>> keys;
    for (int token = 1; keys.size() < 12; ++token) {
        std::vector<int> key{token, 100000, 100001, 100002, 100003};
        if (keys.empty() || setIndex(key) == setIndex(keys.front())) {
            keys.push_back(key);
        }
    }
    std::vector<int> queries;
    std::vector<int> prompt;
    for (size_t i = 0; i < keys.size(); ++i) {
        // Give each colliding key its own CTA, one distinct occurrence and unique successor.
        for (int j = 0; j < 40; ++j) {
            prompt.push_back(400000 + static_cast<int>(i) * 40 + j);
        }
        prompt.insert(prompt.end(), keys[i].begin(), keys[i].end());
        prompt.push_back(200000 + static_cast<int>(i));
        queries.insert(queries.end(), keys[i].begin(), keys[i].end());
    }
    prompt.push_back(999983);  // No longer key can match the query across this final anchor.
    const auto neural = deviceTokens(queries).reshape({12, 5});
    const auto all    = deviceTokens(prompt);
    Arena      arena(1);
    const auto slots = at::zeros({12}, cudaInts()), one = deviceTokens({0}), six = deviceTokens({6});
    Tail       out(12, 2);
    for (int trial = 0; trial < 12; ++trial) {
        seedDSparkNgramSlot(arena.pool, 0, all, prompt.size(), arena.scratch);
        extendDSparkNgramTail(arena.pool, slots, neural, out.ids, out.lengths, out.rates);
        const auto first = out.ids.select(1, 0).cpu();
        for (int i = 0; i < 12; ++i) {
            EXPECT_EQ(first[i].item<int>(), i < 4 ? 0 : 200000 + i);
        }
    }
    auto first = keys.front();
    first.push_back(200000);
    first.insert(first.end(), keys.front().begin(), keys.front().end());
    first.push_back(300000);
    arena.seed(0, first);
    for (int i = 1; i < 12; ++i) {
        auto row = keys[i];
        row.push_back(200000 + i);
        appendDSparkNgramHistory(arena.pool, one, deviceTokens(row).reshape({1, 6}), six);
    }
    auto reinsert = keys.front();
    reinsert.push_back(200000);
    appendDSparkNgramHistory(arena.pool, one, deviceTokens(reinsert).reshape({1, 6}), six);
    appendDSparkNgramAnchor(arena.pool, 0, 999983);
    // The forked key has been evicted then reinserted while the conflicting successor is live.
    extendDSparkNgramTail(arena.pool, slots, neural, out.ids, out.lengths, out.rates);
    EXPECT_EQ(out.lengths[0].item<int>(), 0);
    EXPECT_EQ(out.ids[11][0].item<int>(), 200011);
}

TEST(DSparkNgramTest, GraphReplayUsesMutableSlotIdsAndLengthsAcross256RowsInTwoKernels) {
    const auto                       stream = c10::cuda::getStreamFromPool();
    const c10::cuda::CUDAStreamGuard guard(stream);
    for (int tail_width : {2, 3}) {
        constexpr int batch = 256;
        Arena         arena(2);
        arena.seed(0, {1, 2, 3, 4, 5});
        arena.seed(1, {1, 2, 3, 4, 5});
        std::vector<int> selection(batch, -1);
        selection[0]         = 0;
        selection[batch - 1] = 1;
        auto slots           = at::empty({batch}, cudaInts());
        uploadDSparkNgramSlotIds(selection, slots);
        auto accepts = deviceTokens({41, 42, 43}).reshape({1, 3}).expand({batch, 3}).contiguous();
        accepts[batch - 1].fill_(77);
        auto       len          = at::full({batch}, 3, cudaInts());
        auto       neural       = deviceTokens({1, 2, 3, 4, 5}).reshape({1, 5}).expand({batch, 5});
        const auto neural_rates = at::linspace(0.0, 0.9, 10, cudaInts().dtype(at::kFloat))
                                      .slice(0, 0, 10, 2)
                                      .reshape({1, 5})
                                      .expand({batch, 5});
        Tail            out(batch, 5 + tail_width);
        const auto      suffix     = out.ids.narrow(1, 5, tail_width);
        cudaGraph_t     graph      = nullptr;
        cudaGraphExec_t executable = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(stream.stream(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
        appendDSparkNgramHistory(arena.pool, slots, accepts, len);
        extendDSparkNgramTail(arena.pool, slots, neural, out.ids, out.lengths, out.rates, neural_rates);
        ASSERT_EQ(cudaStreamEndCapture(stream.stream(), &graph), cudaSuccess);
        size_t count = 0;
        ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &count), cudaSuccess);
        ASSERT_EQ(count, 2);
        std::vector<cudaGraphNode_t> nodes(count);
        ASSERT_EQ(cudaGraphGetNodes(graph, nodes.data(), &count), cudaSuccess);
        for (auto node : nodes) {
            cudaGraphNodeType type;
            ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
            EXPECT_EQ(type, cudaGraphNodeTypeKernel);
        }
        ASSERT_EQ(cudaGraphInstantiate(&executable, graph, 0), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(executable, stream.stream()), cudaSuccess);
        EXPECT_TRUE(out.ids.narrow(1, 0, 5).equal(neural));
        EXPECT_TRUE(out.rates.narrow(1, 0, 5).equal(neural_rates));
        const auto expected_rates =
            at::tensor({0.7908f, 0.9125f, 0.9125f}, at::kFloat).to(at::kCUDA).narrow(0, 0, tail_width);
        EXPECT_TRUE(out.rates[0].narrow(0, 5, tail_width).equal(expected_rates));
        EXPECT_EQ(out.rates[1].narrow(0, 5, tail_width).sum().item<float>(), 0.0f);
        EXPECT_TRUE(suffix[0].equal(deviceTokens({41, 42, 43}).narrow(0, 0, tail_width)));
        EXPECT_TRUE(suffix[batch - 1].equal(deviceTokens({77, 77, 77}).narrow(0, 0, tail_width)));
        EXPECT_EQ(out.lengths.sum().item<int>(), 5 * batch + 2 * tail_width);
        selection[0]         = -1;
        selection[11]        = 1;
        selection[batch - 1] = 0;
        uploadDSparkNgramSlotIds(selection, slots);
        len.zero_();
        ASSERT_EQ(cudaGraphLaunch(executable, stream.stream()), cudaSuccess);
        EXPECT_TRUE(suffix[0].equal(deviceTokens({0, 0, 0}).narrow(0, 0, tail_width)));
        EXPECT_TRUE(suffix[11].equal(deviceTokens({77, 77, 77}).narrow(0, 0, tail_width)));
        EXPECT_TRUE(suffix[batch - 1].equal(deviceTokens({41, 42, 43}).narrow(0, 0, tail_width)));
        EXPECT_EQ(out.lengths.sum().item<int>(), 5 * batch + 2 * tail_width);
        EXPECT_EQ(cudaGraphExecDestroy(executable), cudaSuccess);
        EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
}

}  // namespace
}  // namespace rtp_llm
