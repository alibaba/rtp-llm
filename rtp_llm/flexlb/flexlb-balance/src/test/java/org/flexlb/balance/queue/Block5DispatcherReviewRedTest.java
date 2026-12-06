package org.flexlb.balance.queue;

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

import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Deterministic red tests reproducing Block 5 RouteDispatcher priority-ordering across workers and
 * stale TTL wakeup deadlines on TIMED worker queues.
 */
class Block5DispatcherReviewRedTest {
    private static final FlexlbConfig ENTRY_CONFIG = SchedulingTestConfig.newConfig();

    @Test
    void pollReadyInPriorityModeMustNotPopLowerPriorityFromEarlierWorkerOrSameBatch() {
        var p1 = mockPrefill(101L, "groupA");
        var p2 = mockPrefill(102L, "groupA");
        long now = 1_000_000L;
        var snap1 =
                new PrefillEndpoint.SelectionSnapshot(
                        101L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, now);
        var snap2 =
                new PrefillEndpoint.SelectionSnapshot(
                        102L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, now);

        var dispatcher =
                new RouteDispatcher(
                        new PrefillDispatchPolicy.Immediate(true),
                        priorityFifoOrder(),
                        () -> now,
                        true,
                        4,
                        0L);

        // P2 enters readyQueues BEFORE P1 with a lower-priority request.
        var low = request("r-low-p2", 10, 1L);
        var high = request("r-high-p1", 90, 2L);
        assertEquals(
                RouteDispatcher.Admission.Status.QUEUED,
                dispatcher
                        .admitAssignment(
                                low, assignment(p2, 102L, "groupA", 1_000L, now), snap2, false, now)
                        .status());
        assertEquals(
                RouteDispatcher.Admission.Status.QUEUED,
                dispatcher
                        .admitAssignment(
                                high,
                                assignment(p1, 101L, "groupA", 1_000L, now),
                                snap1,
                                false,
                                now)
                        .status());

        var polled = dispatcher.pollReady(2, now, null, c -> true).ready();
        assertEquals(
                List.of(high),
                polled.stream().map(RouteDispatcher.DispatchCandidate::request).toList(),
                "priority-mode pollReady must dispatch only the highest-priority ready bucket"
                        + " and never pop lower-priority work ahead of or alongside high priority");
    }

    @Test
    void queuedAssignmentWithEarlierExpiryOnTimedWorkerMustUpdateEarliestWakeupNanos() {
        var smooth = new PrefillDispatchConfig.SmoothPacingConfig();
        smooth.setBatchTokens(10_000L);
        smooth.setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        smooth.setLeadTimeRatio(0.0);
        smooth.setMinLeadTimeMs(0L);
        smooth.setMaxWaitingRequests(8);

        long t0 = 1_000_000_000L;
        long ttlNanos = TimeUnit.MILLISECONDS.toNanos(500L);
        var clock = new AtomicLong(t0);
        var dispatcher =
                new RouteDispatcher(
                        new PrefillDispatchPolicy.Smooth(smooth, true),
                        priorityFifoOrder(),
                        clock::get,
                        true,
                        4,
                        ttlNanos);

        var p1 = mockPrefill(201L, "groupA");
        // Running batch with duration=1000ms, pending=2000 == floor, elapsed=0 -> next ramp for
        // 2,000 tokens is at t0 + 250ms.
        var timedSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        201L, 1L, 3_000L, 2L, 8, true, 1L, 2_000L, null, 1L, 0L, 1_000L, 10_000L,
                        t0);

        var r1 = request("r-timed-fresh", 50, 1L);
        assertEquals(
                RouteDispatcher.Admission.Status.QUEUED,
                dispatcher
                        .admitAssignment(
                                r1,
                                assignment(p1, 201L, "groupA", 2_000L, t0),
                                timedSnap,
                                false,
                                t0)
                        .status());
        long initialWakeup = dispatcher.earliestWakeupNanos(Long.MAX_VALUE);
        assertEquals(t0 + TimeUnit.MILLISECONDS.toNanos(250L), initialWakeup);

        // Enqueue an older assignment on the SAME TIMED worker whose TTL expires in 50ms
        // (t0 + 50ms < t0 + 250ms) while workerQueue's TIMED ramp stays at t0 + 250ms.
        long olderChosenAt = t0 - TimeUnit.MILLISECONDS.toNanos(450L);
        long expectedExpiry = olderChosenAt + ttlNanos;
        var r2 = request("r-older-expiry", 50, 2L);
        assertEquals(
                RouteDispatcher.Admission.Status.QUEUED,
                dispatcher
                        .admitAssignment(
                                r2,
                                assignment(p1, 201L, "groupA", 2_000L, olderChosenAt),
                                timedSnap,
                                false,
                                t0)
                        .status());

        assertEquals(
                expectedExpiry,
                dispatcher.earliestWakeupNanos(Long.MAX_VALUE),
                "admitAssignment updated earliestExpiryNanos while workerQueue stayed TIMED at the"
                        + " same ramp timestamp, leaving nextDispatchAtNanos stale");
    }

    private static java.util.Comparator<RouteDispatcher.DispatchCandidate> priorityFifoOrder() {
        return java.util.Comparator.comparingInt(
                        (RouteDispatcher.DispatchCandidate c) ->
                                SchedulingQueue.priority(c.request()))
                .reversed()
                .thenComparingLong(c -> c.request().getPlacementSequence());
    }

    private static PrefillEndpoint mockPrefill(long genId, String group) {
        var endpoint = mock(PrefillEndpoint.class);
        var status = mock(WorkerStatus.class);
        when(endpoint.acceptsNewRequests()).thenReturn(true);
        when(endpoint.getStatus()).thenReturn(status);
        when(status.getGenerationId()).thenReturn(genId);
        when(status.getGroup()).thenReturn(group);
        return endpoint;
    }

    private static RequestContext request(String id, int priority, long seq) {
        var ctx = new RequestContext(ENTRY_CONFIG);
        ctx.setRequest(
                Request.builder().requestId(id).seqLen(100L).blockSize(1L).maxNewTokens(0).build());
        ctx.setSchedulingMetadata(SchedulingMetadata.of(priority, null, Long.MAX_VALUE, 50));
        ctx.setPlacementSequence(seq);
        return ctx;
    }

    private static Assignment assignment(
            PrefillEndpoint endpoint,
            long genId,
            String group,
            long computeTokens,
            long chosenAtNanos) {
        var snap =
                new PrefillEndpoint.SelectionSnapshot(
                        genId, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, chosenAtNanos);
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
        return new Assignment(RoleType.PREFILL, group, group, selection, chosenAtNanos);
    }
}
