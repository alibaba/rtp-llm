#include "rtp_llm/cpp/normal_engine/AgreedDpDecodeCoordinator.h"

#include <gtest/gtest.h>
#include <limits>
#include <list>
#include <memory>
#include <stdexcept>
#include <vector>

namespace rtp_llm {
namespace {

class FakeDpControlTransport final: public DpControlTransport {
public:
    explicit FakeDpControlTransport(int world_size): world_size_(world_size) {}

    std::vector<int64_t> allGatherI64(const int64_t* send, size_t count) override {
        calls_.push_back(std::vector<int64_t>(send, send + count));
        std::vector<int64_t> out(static_cast<size_t>(world_size_) * count, 0);
        for (int rank = 0; rank < world_size_; ++rank) {
            const size_t base = static_cast<size_t>(rank) * count;
            for (size_t i = 0; i < count; ++i) {
                out[base + i] = send[i];
            }
            if (!peer_overrides_.empty()) {
                for (size_t i = 0; i < count; ++i) {
                    if (rank < static_cast<int>(peer_overrides_.front().size())
                        && i < peer_overrides_.front()[rank].size()) {
                        out[base + i] = peer_overrides_.front()[rank][i];
                    }
                }
            }
        }
        if (!peer_overrides_.empty()) {
            peer_overrides_.erase(peer_overrides_.begin());
        }
        return out;
    }

    int                                            world_size_;
    std::vector<std::vector<int64_t>>              calls_;
    std::vector<std::vector<std::vector<int64_t>>> peer_overrides_;
};

TEST(AgreedDpDecodeCoordinatorTest, DedicatedTopologyRequiresSingleHostDpAndEp) {
    for (const int world : {2, 4, 8}) {
        EXPECT_TRUE(isAgreedDedicatedDecodeTopology(RoleType::DECODE, 1, 1, world, world, world, world, false));
        EXPECT_FALSE(isAgreedDedicatedDecodeTopology(RoleType::PREFILL, 1, 1, world, world, world, world, false));
        EXPECT_FALSE(isAgreedDedicatedDecodeTopology(RoleType::DECODE, 1, 1, world, world, world, world, true));
        EXPECT_FALSE(isAgreedDedicatedDecodeTopology(RoleType::DECODE, 1, 1, world, world, world, world / 2, false));
        EXPECT_FALSE(isAgreedDedicatedDecodeTopology(RoleType::DECODE, 1, 2, world / 2, world, world, world, false));
    }
    EXPECT_FALSE(isAgreedDedicatedDecodeTopology(RoleType::DECODE, 1, 1, 1, 1, 1, 1, false));
}

TEST(AgreedDpDecodeCoordinatorTest, AdmissionRequiresPdTransitionAndOneSequence) {
    // Field order: fake, context, cache_ready, pd_handoff, beams, sequences,
    // worker_uses_speculation, force_disable_speculation, has_variable_beams.
    EXPECT_FALSE(isAgreedDecodeRequestSupported({false, true, true, false, 1, 1, true, false, false}));
    EXPECT_FALSE(isAgreedDecodeRequestSupported({false, false, false, false, 1, 1, true, false, false}));
    EXPECT_TRUE(isAgreedDecodeRequestSupported({false, false, true, false, 1, 1, true, false, false}));
    EXPECT_TRUE(isAgreedDecodeRequestSupported({false, false, true, false, 1, 0, true, false, false}));
    EXPECT_FALSE(isAgreedDecodeRequestSupported({false, false, true, false, 1, -1, true, false, false}));
    EXPECT_FALSE(isAgreedDecodeRequestSupported({false, false, true, false, 1, 2, true, false, false}));
    EXPECT_FALSE(isAgreedDecodeRequestSupported({false, false, true, false, 0, 1, true, false, false}));
    EXPECT_FALSE(isAgreedDecodeRequestSupported({false, false, true, false, -1, 1, true, false, false}));
    EXPECT_FALSE(isAgreedDecodeRequestSupported({false, false, true, false, 2, 1, true, false, false}));
    EXPECT_FALSE(isAgreedDecodeRequestSupported({false, false, true, false, 1, 1, true, false, true}));
    EXPECT_FALSE(isAgreedDecodeRequestSupported({false, false, true, false, 1, 1, true, true, false}));
    // Fresh PD handoff arrives with context=true and cache_ready=false before scheduler KV init.
    EXPECT_TRUE(isAgreedDecodeRequestSupported({false, true, false, true, 1, 1, false, true, false}));
    EXPECT_TRUE(isAgreedDecodeRequestSupported({false, true, false, true, 1, 1, true, false, false}));
    EXPECT_FALSE(isAgreedDecodeRequestSupported({false, true, false, true, 1, 1, true, true, false}));
    // Completed handoff on an ordinary worker permits force_disable_speculation=true.
    EXPECT_TRUE(isAgreedDecodeRequestSupported({false, false, true, false, 1, 1, false, true, false}));
    EXPECT_TRUE(isAgreedDecodeRequestSupported({true, false, false, false, 1, 1, true, false, false}));
}

TEST(AgreedDpDecodeCoordinatorTest, ControlAndRoundClassification) {
    using Vote = AgreedDecodeControlVote;
    EXPECT_EQ(classifyAgreedDecodeControl({static_cast<int64_t>(Vote::RUN), static_cast<int64_t>(Vote::RUN)}),
              DecodeReplicaRound::EXECUTE);
    EXPECT_EQ(classifyAgreedDecodeControl({static_cast<int64_t>(Vote::RUN), static_cast<int64_t>(Vote::PAUSE)}),
              DecodeReplicaRound::PAUSED);
    EXPECT_EQ(classifyAgreedDecodeControl({static_cast<int64_t>(Vote::PAUSE), static_cast<int64_t>(Vote::STOP)}),
              DecodeReplicaRound::STOP);

    EXPECT_EQ(classifyAgreedDecodeRound({0, 0, 0, 0}), DecodeReplicaRound::IDLE);
    EXPECT_EQ(classifyAgreedDecodeRound({0, 0, 0, 2}), DecodeReplicaRound::EXECUTE);
    EXPECT_EQ(classifyAgreedDecodeRound({0, 0, 0, 0, 0, 1, 0, 0}), DecodeReplicaRound::EXECUTE);
    EXPECT_EQ(classifyAgreedDecodeRound({0, -1, 0, 2}), DecodeReplicaRound::INVALID);
    EXPECT_EQ(classifyAgreedDecodeRound({}), DecodeReplicaRound::INVALID);
}

TEST(AgreedDpDecodeCoordinatorTest, RemoveFakeStreamsOnlyWhenRealRequestsCanExecute) {
    struct Stream {
        bool fake    = false;
        bool context = false;
        int  batch   = 1;
        bool isFakeStream() const {
            return fake;
        }
        bool isContextStream() const {
            return context;
        }
        int nextBatchSize() const {
            return batch;
        }
    };
    const Stream             fake{true};
    const Stream             real{};
    const Stream             context{false, true};
    const Stream             beams{false, false, 2};
    std::list<const Stream*> streams{&fake};
    EXPECT_EQ(normalizeAndCountScheduledDecodeRequests(streams), 0);
    EXPECT_EQ(streams.size(), 1u);
    streams.push_back(&real);
    EXPECT_EQ(normalizeAndCountScheduledDecodeRequests(streams), 1);
    EXPECT_EQ(streams.size(), 1u);
    EXPECT_EQ(streams.front(), &real);
    int invalid_count = 0;
    streams.push_back(&context);
    streams.push_back(&beams);
    EXPECT_EQ(normalizeAndCountScheduledDecodeRequests(streams, [&](const Stream*) { ++invalid_count; }), 1);
    EXPECT_EQ(invalid_count, 2);
    ASSERT_EQ(streams.size(), 1u);
    EXPECT_EQ(streams.front(), &real);
}

TEST(AgreedDpDecodeCoordinatorTest, CaptureBucketsAndCandidateSelection) {
    EXPECT_TRUE(validAgreedDecodeCaptureBuckets({1, 2, 4, 8}, 8, 4));
    EXPECT_FALSE(validAgreedDecodeCaptureBuckets({}, 8, 4));
    EXPECT_FALSE(validAgreedDecodeCaptureBuckets({1, 1, 2}, 8, 4));
    EXPECT_FALSE(validAgreedDecodeCaptureBuckets({1, std::numeric_limits<int>::max()}, 8, 4));
    EXPECT_EQ(agreedDecodeRequestBucket(3, {1, 2, 4, 8}), 4);
    EXPECT_EQ(agreedDecodeRequestBucket(9, {1, 2, 4, 8}), 0);
    EXPECT_EQ(agreedDecodeRequestBucket(0, {1, 2, 4, 8}), 0);

    const auto warmup = agreedDecodeCandidate(DecodeExecutionPhase::TARGET, 1, 4, {});
    EXPECT_EQ(warmup.mode, DecodeExecutionMode::EAGER);
    EXPECT_EQ(warmup.bucket, 0);
    const auto serving = agreedDecodeCandidate(DecodeExecutionPhase::TARGET_VERIFY, 4, 4, {1, 2, 4});
    EXPECT_EQ(serving.mode, DecodeExecutionMode::GRAPH);
    EXPECT_EQ(serving.bucket, 4);
}

TEST(AgreedDpDecodeCoordinatorTest, InvocationRecordMatching) {
    AgreedDecodeRecord target{12, AgreedDecodeControl::ROUND, 3};
    auto               peer = target;
    peer.value              = 1;  // Local request counts legitimately differ across DP ranks.
    EXPECT_TRUE(matchingAgreedDecodeInvocation(target, peer));

    peer.sequence++;
    EXPECT_FALSE(matchingAgreedDecodeInvocation(target, peer));
    peer         = target;
    peer.control = AgreedDecodeControl::ROUND_CONTROL;
    EXPECT_FALSE(matchingAgreedDecodeInvocation(target, peer));
}

TEST(AgreedDpDecodeCoordinatorTest, CoordinatorProtocolWithInjectedTransport) {
    auto                      owned     = std::make_unique<FakeDpControlTransport>(2);
    auto*                     transport = owned.get();
    AgreedDpDecodeCoordinator coordinator(2, {1, 4}, std::move(owned));

    // Startup catalog agreement succeeds on match and fails on mismatch.
    coordinator.verifyCapturedCatalog(0x1234);
    transport->peer_overrides_.push_back({{2, static_cast<int64_t>(AgreedDecodeControl::CAPTURE_CATALOG), 0x1234},
                                          {2, static_cast<int64_t>(AgreedDecodeControl::CAPTURE_CATALOG), 0x9999}});
    EXPECT_THROW(coordinator.verifyCapturedCatalog(0x1234), std::runtime_error);

    // Round execution uses max across ranks with 0 collectives in resolveExecution.
    EXPECT_EQ(coordinator.beginRound(/*paused=*/false, /*stopping=*/false), DecodeReplicaRound::EXECUTE);
    transport->peer_overrides_.push_back({{4, static_cast<int64_t>(AgreedDecodeControl::ROUND), 1},
                                          {4, static_cast<int64_t>(AgreedDecodeControl::ROUND), 3}});
    EXPECT_EQ(coordinator.agreeScheduledRequests(1), DecodeReplicaRound::EXECUTE);
    const size_t calls_before_resolve = transport->calls_.size();
    const auto   exec                 = coordinator.resolveExecution(DecodeExecutionPhase::TARGET_VERIFY, 2, 1);
    EXPECT_EQ(transport->calls_.size(), calls_before_resolve);
    EXPECT_EQ(exec.mode, DecodeExecutionMode::GRAPH);
    EXPECT_EQ(exec.bucket, 4);
    EXPECT_EQ(exec.token_width, 2);

    // Speculative status vote requires all peers ok and flags an agreed failure.
    EXPECT_FALSE(coordinator.hasAgreedFailure());
    transport->peer_overrides_.push_back({{5, static_cast<int64_t>(AgreedDecodeControl::SPECULATIVE_STATUS), 1},
                                          {5, static_cast<int64_t>(AgreedDecodeControl::SPECULATIVE_STATUS), 0}});
    EXPECT_FALSE(coordinator.agreeSpeculativeStatus(true));
    EXPECT_TRUE(coordinator.hasAgreedFailure());

    // Starting a new round clears agreed_failure_, and an invalid scheduled round flags it again.
    EXPECT_EQ(coordinator.beginRound(/*paused=*/false, /*stopping=*/false), DecodeReplicaRound::EXECUTE);
    EXPECT_FALSE(coordinator.hasAgreedFailure());
    transport->peer_overrides_.push_back({{7, static_cast<int64_t>(AgreedDecodeControl::ROUND), 1},
                                          {7, static_cast<int64_t>(AgreedDecodeControl::ROUND), -1}});
    EXPECT_EQ(coordinator.agreeScheduledRequests(1), DecodeReplicaRound::INVALID);
    EXPECT_TRUE(coordinator.hasAgreedFailure());

    // Op mismatch on control header is rejected immediately.
    transport->peer_overrides_.push_back({{8, static_cast<int64_t>(AgreedDecodeControl::ROUND_CONTROL), 0},
                                          {8, static_cast<int64_t>(AgreedDecodeControl::ROUND), 0}});
    EXPECT_THROW((void)coordinator.beginRound(/*paused=*/false, /*stopping=*/false), std::runtime_error);
    EXPECT_FALSE(coordinator.hasAgreedFailure());
}

TEST(AgreedDpDecodeCoordinatorTest, ConsecutivePlannedAndCapturedCatalogChecks) {
    auto                      owned     = std::make_unique<FakeDpControlTransport>(2);
    auto*                     transport = owned.get();
    AgreedDpDecodeCoordinator coordinator(2, {1, 4}, std::move(owned));

    // Pre-capture planned catalog agreement followed by post-capture digest check.
    coordinator.verifyCapturedCatalog(0x1111);
    coordinator.verifyCapturedCatalog(0x2222);
    EXPECT_EQ(transport->calls_.size(), 2u);

    // Mismatched planned catalog throws immediately before post-capture verification runs.
    transport->peer_overrides_.push_back({{3, static_cast<int64_t>(AgreedDecodeControl::CAPTURE_CATALOG), 0x1111},
                                          {3, static_cast<int64_t>(AgreedDecodeControl::CAPTURE_CATALOG), 0x3333}});
    EXPECT_THROW(coordinator.verifyCapturedCatalog(0x1111), std::runtime_error);
    EXPECT_EQ(transport->calls_.size(), 3u);
}

}  // namespace
}  // namespace rtp_llm
