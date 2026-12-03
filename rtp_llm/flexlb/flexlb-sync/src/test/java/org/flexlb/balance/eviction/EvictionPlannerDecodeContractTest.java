package org.flexlb.balance.eviction;

import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.DecodeEndpoint.DecodeRequestView;
import org.flexlb.balance.eviction.EngineCancelChannel.CancelAck;
import org.flexlb.balance.preemption.CancelTarget;
import org.flexlb.config.PreemptionConfig;
import org.flexlb.config.VictimStage;
import org.flexlb.enums.DecodeTaskPhase;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;

import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

/**
 * Exact-value contracts for {@link EvictionPlanner#planDecode}: the frozen
 * decode admission recompute of {@code current − victims + incoming} for
 * slot and KV capacity.
 *
 * <p>Requirements under test:
 * <ul>
 *   <li>Slot deficit = max(0, runningStreams + 1 − concurrencyLimit). No deficit → no eviction.</li>
 *   <li>Both prompt supply and complete-output usage must fit the same KV budget as admission.</li>
 *   <li>Equal-priority entries are NEVER victims (strict &lt;).</li>
 *   <li>Greedy KV selection takes the largest-bucket release first; covers the
 *       deficit exactly or fails entirely—never a partial set.</li>
 *   <li>Cost = h × f(priority) × g(phase) [× lengthWaste for KV], with exact numeric values.</li>
 * </ul>
 */
@DisplayName("EvictionPlanner.planDecode recompute contracts")
class EvictionPlannerDecodeContractTest {

    private static final long H_SLOT = 4L;
    private static final long H_KV = 8L;
    private static final EngineCancelChannel SUPPORTING_CHANNEL =
            new EngineCancelChannel() {
                @Override
                public boolean isSupported(DecodeEndpoint endpoint) {
                    return true;
                }

                @Override
                public CompletableFuture<CancelAck> cancel(
                        CancelTarget target, String a, long b) {
                    return CompletableFuture.completedFuture(CancelAck.ACCEPTED);
                }
            };

    private static PreemptionConfig engineOwned() {
        PreemptionConfig p = new PreemptionConfig();
        p.setAllowedVictimStages(EnumSet.of(VictimStage.DECODE_ENGINE_OWNED));
        return p;
    }

    private static DecodeRequestView accepted(long id, int priority, long kvTokens) {
        return new DecodeRequestView(
                String.valueOf(id), priority, kvTokens, kvTokens,
                DecodeTaskPhase.ACCEPTED_NOT_RUNNING,
                true, 0L, false, false);
    }

    private static DecodeRequestView running(long id, int priority, long kvTokens) {
        return new DecodeRequestView(String.valueOf(id), priority, kvTokens, kvTokens, DecodeTaskPhase.RUNNING,
                true, 0L, false, false);
    }

    private static DecodeEndpointSnapshot endpoint(
            long realKvAvailable, long realKvTotal,
            int engineRequests, long engineLimit,
            List<DecodeRequestView> candidates) {
        return endpoint(realKvAvailable, realKvTotal, engineRequests, engineLimit, 0, -1, candidates);
    }

    private static DecodeEndpointSnapshot endpoint(
            long realKvAvailable, long realKvTotal, int engineRequests, long engineLimit,
            int runningStreams, long runningLimit, List<DecodeRequestView> candidates) {
        return new DecodeEndpointSnapshot(
                null, "decode-a", new DecodeEndpoint.AdmissionCapacity(engineLimit, 100L, runningLimit),
                new DecodeEndpoint.CapacityUsage(
                        engineRequests, runningStreams, realKvTotal, realKvAvailable, 0L,
                        Math.max(0L, realKvTotal - realKvAvailable)),
                List.of(), candidates.stream().filter(v -> v.phase() == DecodeTaskPhase.ACCEPTED_NOT_RUNNING).toList(),
                candidates.stream().filter(v -> v.phase() == DecodeTaskPhase.RUNNING).toList());
    }

    private static DecodeEvictionProposal plan(
            int priority, long hardKvTokens, DecodeEndpointSnapshot ep,
            Map<String, String> failures) {
        return EvictionPlanner.planDecode(
                priority, hardKvTokens, hardKvTokens, List.of(ep), engineOwned(), SUPPORTING_CHANNEL, failures);
    }

    private static List<Long> victimIds(DecodeEvictionProposal p) {
        return p.victims().stream().map(DecodeRequestView::requestId).map(Long::parseLong).toList();
    }

    // ─── No deficit ─────────────────────────────────────────────────────

    @Nested
    @DisplayName("No deficit")
    class NoDef {

        @Test
        void sufficientCapacityReportsNoDeficit() {
            // slotDeficit = max(0, 2+1-4) = 0; kvDeficit = 200 < 500 → 0.
            Map<String, String> f = new HashMap<>();
            assertNull(plan(70, 200L,
                    endpoint(500L, 1000L, 2, 4L, List.of()), f));
            assertEquals("decode_capacity_sufficient", f.get("decode-a"));
        }
    }

    // ─── Slot deficit ───────────────────────────────────────────────────

    @Nested
    @DisplayName("Slot deficit recompute")
    class SlotDef {

        @Test
        void oneSlotDeficitEvictsRunningStreamEvenWhenAcceptedVictimCostsLess() {
            // slotDeficit = max(0, 1+1-1) = 1; kvDeficit = 0 (realKvTotal=0).
            Map<String, String> f = new HashMap<>();
            DecodeEvictionProposal p = plan(70, 0L,
                    endpoint(1000L, 0L, 2, -1L, 1, 1L,
                            List.of(accepted(2L, 10, 128L), running(1L, 30, 128L))), f);
            assertEquals(List.of(1L), victimIds(p));
            assertEquals(DecodeEvictionProposal.CASE_SLOT, p.evictionCase());
            // cost = H_SLOT * f(30) * g(RUNNING) = 4 * 1 * 64 = 256
            assertEquals(256L, p.totalCost());
            assertEquals(128L, p.freedKvTokens());
        }

        @Test
        void previouslyRunningOwnerCannotFreeTheSlotOfAnUnattributedStream() {
            var retained = new DecodeRequestView("2", 10, 128L, 128L, DecodeTaskPhase.RUNNING,
                    true, 0L, false, false, false);
            Map<String, String> failures = new HashMap<>();
            assertNull(plan(70, 0L, endpoint(1000L, 1000L, 2, -1L, 1, 1L, List.of(retained)), failures));
            assertEquals("insufficient_lower_priority_candidates", failures.get("decode-a"));
        }

        @Test
        void engineRequestLimitCanReclaimAnAcceptedSlotWithoutPreemptingRunningWork() {
            DecodeEvictionProposal proposal = plan(70, 0L, endpoint(1000L, 1000L, 2, 2L, 1, 2L,
                    List.of(accepted(2L, 30, 128L), running(1L, 30, 128L))), new HashMap<>());
            assertEquals(List.of(2L), victimIds(proposal));
            assertEquals(64L, proposal.totalCost());
        }

        @Test
        void simultaneousLimitsReuseTheRunningVictimForBothDeficits() {
            DecodeEvictionProposal proposal = plan(70, 0L, endpoint(1000L, 1000L, 3, 2L, 1, 1L,
                    List.of(accepted(1L, 10, 128L), accepted(2L, 20, 128L), running(3L, 30, 128L))),
                    new HashMap<>());
            assertEquals(List.of(1L, 3L), victimIds(proposal));
        }

        @Test
        void equalPriorityCandidateNeverYields() {
            Map<String, String> f = new HashMap<>();
            assertNull(plan(70, 0L,
                    endpoint(1000L, 0L, 1, 1L, List.of(running(1L, 70, 128L))), f));
            assertEquals("insufficient_lower_priority_candidates", f.get("decode-a"));
        }

        @Test
        void noPriorityCandidateNeverYields() {
            Map<String, String> f = new HashMap<>();
            assertNull(plan(70, 0L,
                    endpoint(1000L, 0L, 1, 1L, List.of(running(1L, 0, 128L))), f));
            assertEquals("insufficient_lower_priority_candidates", f.get("decode-a"));
        }
    }

    // ─── KV deficit ─────────────────────────────────────────────────────

    @Nested
    @DisplayName("KV deficit recompute")
    class KvDef {

        @Test
        void freeingKvFromAnAcceptedStreamStillRequiresASeparateRunningSlot() {
            DecodeEvictionProposal proposal = plan(70, 256L,
                    endpoint(100L, 1000L, 2, -1L, 1, 1L,
                            List.of(accepted(2L, 10, 256L), running(1L, 30, 32L))), new HashMap<>());
            assertEquals(List.of(1L, 2L), victimIds(proposal));
            assertEquals(DecodeEvictionProposal.CASE_SLOT_AND_KV, proposal.evictionCase());
        }

        @Test
        void greedyKvSelectionTakesTheLargestReleaseFirst() {
            // limit=0→slotDeficit=0. kvDeficit = 300 - 100 = 200.
            // Two victims: kv2048(bucket2) and kv512(bucket1). Largest bucket first;
            // 2048 alone covers 200 → sole victim.
            Map<String, String> f = new HashMap<>();
            DecodeEvictionProposal p = plan(70, 300L,
                    endpoint(100L, 1000L, 0, 0L,
                            List.of(accepted(1L, 30, 2048L), accepted(2L, 30, 512L))), f);
            assertEquals(List.of(1L), victimIds(p));
            assertEquals(DecodeEvictionProposal.CASE_KV, p.evictionCase());
            // cost = H_KV * f(30) * g(ACCEPTED) * lengthWasteCost(2048)
            //      = 8 * 1 * 16 * round(sqrt(ceil(2048/1024))) = 8*16*round(sqrt(2))
            //      = 8 * 16 * 1 = 128  (sqrt(2)=1.41→round=1)
            assertEquals(128L, p.totalCost());
            assertEquals(2048L, p.freedKvTokens());
        }

        @Test
        void kvGreedyExactlyMeetsDeficitWithTwoVictims() {
            // kvDeficit = 700 - 100 = 600. Victims: kv512 + kv512 = 1024 >= 600.
            // But greedy takes one by one. First 512 < 600, so adds second.
            Map<String, String> f = new HashMap<>();
            DecodeEvictionProposal p = plan(70, 700L,
                    endpoint(100L, 1000L, 0, 0L,
                            List.of(accepted(1L, 30, 512L), accepted(2L, 30, 512L))), f);
            assertEquals(2, p.victims().size());
            assertEquals(1024L, p.freedKvTokens());
        }

        @Test
        void insufficientReleasableKvIsInfeasible() {
            // kvDeficit = 100000 - 100 = 99900. Only 128 releasable.
            Map<String, String> f = new HashMap<>();
            assertNull(plan(70, 100_000L,
                    endpoint(100L, 1000L, 0, 0L, List.of(accepted(1L, 30, 128L))), f));
            assertEquals("insufficient_releasable_kv", f.get("decode-a"));
        }
    }
}
