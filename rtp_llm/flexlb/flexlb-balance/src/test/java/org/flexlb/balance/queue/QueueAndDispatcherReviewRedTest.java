package org.flexlb.balance.queue;

import org.flexlb.balance.queue.SchedulingQueue.WaitScope;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.schedule.RequestContext;
import org.flexlb.balance.schedule.SchedulingMetadata;
import org.flexlb.balance.schedule.SchedulingTestConfig;
import org.flexlb.balance.strategy.PrefillSelectionStrategy;
import org.flexlb.balance.strategy.PrefillSelectionStrategy.Assignment;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.scheduler.PrefillDispatchConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.status.WorkerStatus;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Deterministic regression tests verifying purified OrderedRequestQueue parked-bucket separation,
 * probe-round rotation, group isolation, and SMOOTH idle single-cross-line pacing.
 */
class QueueAndDispatcherReviewRedTest {
    private static final FlexlbConfig ENTRY_CONFIG = SchedulingTestConfig.newConfig();

    @Test
    void scanForPlanningCandidatesNeverConsumesBudgetOnParkedWaiters() {
        var queue = new OrderedRequestQueue(true);
        var scope = new WaitScope(RoleType.DECODE, "groupA");
        for (int i = 0; i < 20; i++) {
            var parked = request("r-parked-" + i, 90, 100L, 0);
            queue.add(parked);
            queue.park(parked, scope);
        }
        var ready = request("r-ready-low", 10, 100L, 0);
        queue.add(ready);

        // With scanBudget=1, the ready request must still be found immediately because parked
        // waiters live in parkedByScope rather than readyBuckets.
        var candidates = queue.scanForPlanningCandidates(1, 1, r -> true);
        assertEquals(1, candidates.size());
        assertEquals("r-ready-low", candidates.getFirst().getRequestId());
    }

    @Test
    void pollHighestParkedRotatesProbePastOversizedHeadInFifoMode() {
        var queue = new OrderedRequestQueue(false);
        var scope = new WaitScope(RoleType.DECODE, null);
        var large = request("r-large-head", 50, 800L, 0);
        var small = request("r-small-behind", 50, 200L, 0);
        queue.add(large);
        queue.add(small);
        queue.park(large, scope);
        queue.park(small, scope);

        // Probe round 1 picks the oversized head first; after re-parking, round 1 rotates to small.
        var first = queue.pollHighestParked(scope, 1L, r -> true);
        assertEquals("r-large-head", first.getRequestId());
        queue.park(large, scope);

        assertTrue(queue.hasUnprobedParked(scope, 0, 1L, r -> true));
        var second = queue.pollHighestParked(scope, 1L, r -> true);
        assertEquals("r-small-behind", second.getRequestId());
        queue.park(small, scope);

        assertFalse(queue.hasUnprobedParked(scope, 0, 1L, r -> true));
        assertNull(queue.pollHighestParked(scope, 1L, r -> true));

        // Probe round 2 wraps back to the original FIFO head.
        var third = queue.pollHighestParked(scope, 2L, r -> true);
        assertEquals("r-large-head", third.getRequestId());
    }

    @Test
    void pollHighestParkedInPriorityModeRotatesOnlyWithinHighestParkedPriorityBucket() {
        var queue = new OrderedRequestQueue(true);
        var scope = new WaitScope(RoleType.DECODE, null);
        var high1 = request("r-high-1", 90, 800L, 0);
        var high2 = request("r-high-2", 90, 200L, 0);
        var low = request("r-low", 10, 100L, 0);
        queue.add(high1);
        queue.add(high2);
        queue.add(low);
        queue.park(high1, scope);
        queue.park(high2, scope);
        queue.park(low, scope);

        var tick1 = queue.pollHighestParked(scope, 1L, r -> true);
        assertEquals("r-high-1", tick1.getRequestId());
        queue.park(high1, scope);

        var tick2 = queue.pollHighestParked(scope, 1L, r -> true);
        assertEquals("r-high-2", tick2.getRequestId());
        queue.park(high2, scope);

        // Once priority 90 is exhausted in round 1, must NOT fall through to low (priority 10).
        assertFalse(queue.hasUnprobedParked(scope, 90, 1L, r -> true));
        assertNull(queue.pollHighestParked(scope, 1L, r -> true));

        // Round 2 wraps back to priority 90 head.
        var tick3 = queue.pollHighestParked(scope, 2L, r -> true);
        assertEquals("r-high-1", tick3.getRequestId());
    }

    @Test
    void smoothPolicyOnIdleEngineMustOnlyAllowOneCrossLineOversizedRequestPerPoll() {
        var endpoint = acceptingPrefill(77L);
        var smooth = new PrefillDispatchConfig.SmoothPacingConfig();
        smooth.setBatchTokens(10_000L);
        smooth.setSafetyFloorRatio(0.2);
        smooth.setLeadTimeRatio(0.2);
        smooth.setMinLeadTimeMs(20L);
        smooth.setMaxWaitingRequests(8);
        long now = 1_000_000_000L;
        var idleSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        77L, 1L, 0L, 0L, 8, true, 0L, 0L, null, 0L, 0L, 0L, 0L, now);
        var dispatcher =
                new RouteDispatcher(
                        new PrefillDispatchPolicy.Smooth(smooth, false),
                        java.util.Comparator.comparingLong(c -> c.request().getPlacementSequence()),
                        () -> now,
                        false,
                        Integer.MAX_VALUE,
                        0L);

        var requests = new ArrayList<RequestContext>();
        for (int i = 1; i <= 4; i++) {
            var req = request("r-oversized-" + i, 50, 100_000L, 0);
            req.setPlacementSequence(i);
            requests.add(req);
            assertEquals(
                    RouteDispatcher.Admission.Status.QUEUED,
                    dispatcher
                            .admitAssignment(
                                    req,
                                    assignment(endpoint, 77L, 100_000L, now),
                                    idleSnap,
                                    false,
                                    now)
                            .status());
        }

        var polled = dispatcher.pollReady(4, now, null, c -> true).ready();

        assertEquals(
                1,
                polled.size(),
                "SMOOTH on idle engine allowed "
                        + polled.size()
                        + " oversized requests past batchTokens in one poll (contract: at most 1)");
    }

    @Test
    void highestParkedPriorityRespectsGroupIsolationAndEligibility() {
        var queue = new OrderedRequestQueue(true);
        var highGroupA = request("r-high-a", 90, 500L, 0);
        queue.add(highGroupA);
        queue.park(highGroupA, new WaitScope(RoleType.DECODE, "groupA"));

        assertEquals(
                90,
                queue.highestParkedPriority(new WaitScope(RoleType.DECODE, "groupA"), r -> true));
        assertEquals(
                Integer.MIN_VALUE,
                queue.highestParkedPriority(new WaitScope(RoleType.DECODE, "groupB"), r -> true));
        assertEquals(
                Integer.MIN_VALUE,
                queue.highestParkedPriority(new WaitScope(RoleType.DECODE, null), r -> true));
        assertEquals(
                Integer.MIN_VALUE,
                queue.highestParkedPriority(new WaitScope(RoleType.DECODE, "groupA"), r -> false));
    }

    private static PrefillEndpoint acceptingPrefill(long genId) {
        var prefill = mock(PrefillEndpoint.class);
        var status = mock(WorkerStatus.class);
        when(prefill.acceptsNewRequests()).thenReturn(true);
        when(prefill.getStatus()).thenReturn(status);
        when(status.getGenerationId()).thenReturn(genId);
        return prefill;
    }

    private static RequestContext request(String id, int priority, long seqLen, int maxNewTokens) {
        var ctx = new RequestContext(ENTRY_CONFIG);
        ctx.setRequest(
                Request.builder()
                        .requestId(id)
                        .seqLen(seqLen)
                        .blockSize(1L)
                        .maxNewTokens(maxNewTokens)
                        .build());
        ctx.setSchedulingMetadata(SchedulingMetadata.of(priority, null, Long.MAX_VALUE, 50));
        return ctx;
    }

    private static Assignment assignment(
            PrefillEndpoint endpoint, long genId, long computeTokens, long chosenAtNanos) {
        var snap =
                new PrefillEndpoint.SelectionSnapshot(
                        genId, 1L, 0L, 0L, 8, true, 0L, 0L, null, 0L, 0L, 0L, 0L, chosenAtNanos);
        var selection =
                new PrefillSelectionStrategy.Selection(
                        "127.0.0.1:" + genId,
                        genId,
                        computeTokens,
                        0L,
                        0L,
                        0L,
                        null,
                        endpoint,
                        null,
                        snap);
        return new Assignment(RoleType.PREFILL, null, null, selection, chosenAtNanos);
    }
}
