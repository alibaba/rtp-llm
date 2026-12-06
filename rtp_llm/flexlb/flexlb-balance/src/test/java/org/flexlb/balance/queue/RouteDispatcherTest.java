package org.flexlb.balance.queue;

import org.flexlb.balance.queue.RouteDispatcher.RemovedEntry;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.schedule.RequestContext;
import org.flexlb.balance.schedule.SchedulingMetadata;
import org.flexlb.balance.strategy.PrefillSelectionStrategy;
import org.flexlb.balance.strategy.PrefillSelectionStrategy.Assignment;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.scheduler.PrefillDispatchConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.status.WorkerStatus;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Set;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Verifies per-Prefill RouteDispatcher ordering, 1-hop immediate reservation, policy-driven
 * pacing, cancellation wakeup recalculation, oversized-head small-request bypass, in-flight
 * release waking, per-group buffer metrics, exact TTL expiry tracking, and worker unavailability
 * draining.
 */
class RouteDispatcherTest {
    @Test
    void respectsConfiguredPriorityBeforeMinComputeOrderAndFifoFallback() {
        var endpoint = acceptingPrefill(11L);
        long now = 1_000_000L;
        var snap =
                new PrefillEndpoint.SelectionSnapshot(
                        11L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, now);
        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Immediate(true),
                        order(PrefillDispatchConfig.QueueOrder.MIN_COMPUTE, true),
                        () -> now,
                        true);

        var lowBig = request("low-big", 10, 1L);
        var lowSmall = request("low-small", 10, 2L);
        var highBig = request("high-big", 90, 3L);
        var highSmall = request("high-small", 90, 4L);

        enqueue(dispatcher, lowBig, assignment(endpoint, 11L, 5000L, 0L, now), snap, now);
        enqueue(dispatcher, lowSmall, assignment(endpoint, 11L, 1000L, 0L, now), snap, now);
        enqueue(dispatcher, highBig, assignment(endpoint, 11L, 4000L, 0L, now), snap, now);
        enqueue(dispatcher, highSmall, assignment(endpoint, 11L, 1000L, 500L, now), snap, now);

        var firstBatch = dispatcher.pollReady(4, now, null, c -> true).ready();
        assertEquals(
                List.of(highSmall, highBig),
                firstBatch.stream().map(RouteDispatcher.DispatchCandidate::request).toList());
        assertEquals(2, dispatcher.size());

        var secondBatch = dispatcher.pollReady(4, now, null, c -> true).ready();
        assertEquals(
                List.of(lowSmall, lowBig),
                secondBatch.stream().map(RouteDispatcher.DispatchCandidate::request).toList());
        assertEquals(0, dispatcher.size());
    }

    @Test
    void respectsCustomInjectedCandidateOrderWithoutHardcodingQueueOrder() {
        var endpoint = acceptingPrefill(12L);
        long now = 1_000_000L;
        var snap =
                new PrefillEndpoint.SelectionSnapshot(
                        12L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, now);
        Comparator<RouteDispatcher.DispatchCandidate> largestComputeFirst =
                Comparator.comparingLong(
                                (RouteDispatcher.DispatchCandidate c) ->
                                        c.assignment().computeTokens())
                        .reversed();
        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Immediate(false),
                        largestComputeFirst,
                        () -> now,
                        false);

        var small = request("small", 50, 1L);
        var large = request("large", 50, 2L);
        var medium = request("medium", 50, 3L);

        enqueue(dispatcher, small, assignment(endpoint, 12L, 1000L, 0L, now), snap, now);
        enqueue(dispatcher, large, assignment(endpoint, 12L, 5000L, 0L, now), snap, now);
        enqueue(dispatcher, medium, assignment(endpoint, 12L, 3000L, 0L, now), snap, now);

        var polled = dispatcher.pollReady(3, now, null, c -> true).ready();
        assertEquals(
                List.of(large, medium, small),
                polled.stream().map(RouteDispatcher.DispatchCandidate::request).toList());
    }

    @Test
    void immediateAdmissionRespectsQueuedWaitersAndNewerWorkerSnapshot() {
        var endpoint = acceptingPrefill(68L);
        long t0 = 1_000_000_000L;
        var freeSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        68L, 1L, 0L, 0L, 2, true, 0L, 0L, null, 0L, 0L, 0L, 0L, t0);
        var fullSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        68L, 2L, 1_000L, 1L, 2, true, 1L, 1_000L, null, 0L, 0L, 0L, 0L, t0 + 1L);

        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Immediate(false),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, false),
                        () -> t0 + 2L,
                        false);
        var p0 = assignment(endpoint, 68L, 1_000L, 0L, t0);
        var reserved0 = dispatcher.admitAssignment(request("r0", 50, 1L), p0, freeSnap, true, t0);
        assertEquals(RouteDispatcher.Admission.Status.IMMEDIATE, reserved0.status());
        // Now 1 inflight + 1 reported on fullSnap = 2/2 full: stale freeSnap must queue, not run
        // immediately.
        dispatcher.updateSnapshot(fullSnap);
        var r1 = request("r1", 50, 2L);
        var queued =
                dispatcher.admitAssignment(
                        r1, assignment(endpoint, 68L, 1_000L, 0L, t0), freeSnap, true, t0);
        assertEquals(RouteDispatcher.Admission.Status.QUEUED, queued.status());
        dispatcher.remove(r1);

        // After finishing inflight with freeSnap(v3), immediate reservation succeeds again.
        var freeAgain =
                new PrefillEndpoint.SelectionSnapshot(
                        68L, 3L, 0L, 0L, 2, true, 0L, 0L, null, 0L, 0L, 0L, 0L, t0 + 3L);
        dispatcher.finishDispatch(reserved0.immediateDispatch(), freeAgain);
        assertEquals(
                RouteDispatcher.Admission.Status.IMMEDIATE,
                dispatcher
                        .admitAssignment(
                                request("r2", 50, 3L),
                                assignment(endpoint, 68L, 1_000L, 0L, t0),
                                freeAgain,
                                true,
                                t0)
                        .status());
    }

    @ParameterizedTest(name = "pending token limit with immediate dispatch enabled={0}")
    @ValueSource(booleans = {true, false})
    void dispatchWaitsUntilPendingTokensPlusIncomingTokensFit(boolean allowImmediate) {
        var endpoint = acceptingPrefill(68L);
        long now = 1_000_000L;
        var busy =
                new PrefillEndpoint.SelectionSnapshot(
                        68L, 1L, 100L, 2L, 8, true, 1L, 90L, 100L, 1L, 0L, 0L, 0L, now);
        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Immediate(false),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, false),
                        () -> now,
                        false);
        var incoming = request("needs-40", 50, 1L);
        var admission =
                dispatcher.admitAssignment(
                        incoming,
                        assignment(endpoint, busy.generationId(), 40L, 0L, now),
                        busy,
                        allowImmediate,
                        now);

        assertEquals(
                RouteDispatcher.Admission.Status.QUEUED,
                admission.status(),
                "An immediate dispatch would raise pending tokens from 90 to 130");
        assertTrue(
                dispatcher.pollReady(1, now, null, candidate -> true).ready().isEmpty(),
                "A worker queue must hold the same request while only 10 tokens are free");

        var enoughRoom =
                new PrefillEndpoint.SelectionSnapshot(
                        68L, 2L, 70L, 2L, 8, true, 1L, 60L, 100L, 1L, 0L, 0L, 0L, now + 1L);
        dispatcher.updateSnapshot(enoughRoom);
        var ready = dispatcher.pollReady(1, now + 1L, null, candidate -> true).ready();
        assertEquals(
                List.of(incoming),
                ready.stream().map(RouteDispatcher.DispatchCandidate::request).toList(),
                "Exactly 40 free tokens must release the waiting request");
    }

    @Test
    void
            smoothPolicySchedulesWakeupForSmallerRequestBehindOversizedHeadAndCancellingHeadWakesPeer() {
        var smoothConfig = new PrefillDispatchConfig.SmoothPacingConfig();
        smoothConfig.setBatchTokens(10_000L);
        smoothConfig.setSafetyFloorRatio(0.2);
        smoothConfig.setLeadTimeRatio(0.2);
        smoothConfig.setMinLeadTimeMs(20L);
        smoothConfig.setMaxWaitingRequests(8);

        var endpoint = acceptingPrefill(69L);
        long t0 = 1_000_000_000L;
        var nowNanos = new AtomicLong(t0);
        // floor=2000, pending=2000 -> 0 budget now; target=10000.
        // rHuge(9000) exceeds target, rSmall(1000) fits once floor reaches 3000.
        var snap =
                new PrefillEndpoint.SelectionSnapshot(
                        69L, 1L, 12_000L, 2L, 8, true, 1L, 2_000L, null, 1L, 0L, 10_000L, 10_000L,
                        t0);

        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Smooth(smoothConfig, false),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, false),
                        nowNanos::get,
                        false);
        var rHuge = request("r-huge", 50, 1L);
        var rSmall = request("r-small", 50, 2L);
        enqueue(dispatcher, rHuge, assignment(endpoint, 69L, 9_000L, 0L, t0), snap, t0);
        enqueue(dispatcher, rSmall, assignment(endpoint, 69L, 1_000L, 0L, t0), snap, t0);

        long fallback = t0 + 60_000_000_000L;
        long wakeup = dispatcher.earliestWakeupNanos(fallback);
        assertNotEquals(fallback, wakeup);
        assertTrue(wakeup > t0);

        // Cancelling rHuge must preserve timed wakeup for rSmall.
        var removed = dispatcher.remove(rHuge);
        assertNotNull(removed);
        assertFalse(dispatcher.contains(rHuge));
        assertEquals(wakeup, dispatcher.earliestWakeupNanos(fallback));

        nowNanos.set(wakeup);
        var dispatched = dispatcher.pollReady(2, wakeup, null, c -> true).ready();
        assertEquals(1, dispatched.size());
        assertSame(rSmall, dispatched.get(0).request());
    }

    @Test
    void markDispatchFinishedWakesBlockedWaiterWhenInflightSlotFrees() {
        var endpoint = acceptingPrefill(70L);
        long t0 = 1_000_000_000L;
        var snap =
                new PrefillEndpoint.SelectionSnapshot(
                        70L, 1L, 0L, 0L, 1, true, 0L, 0L, null, 0L, 0L, 0L, 0L, t0);
        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Immediate(false),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, false),
                        () -> t0,
                        false);
        var p0 = assignment(endpoint, 70L, 500L, 0L, t0);
        var reserved0 = dispatcher.admitAssignment(request("r0", 50, 0L), p0, snap, true, t0);
        assertEquals(RouteDispatcher.Admission.Status.IMMEDIATE, reserved0.status());

        var r1 = request("r1", 50, 1L);
        enqueue(dispatcher, r1, assignment(endpoint, 70L, 500L, 0L, t0), snap, t0);
        assertTrue(dispatcher.pollReady(1, t0, null, c -> true).ready().isEmpty());

        // Inflight p0 aborts before registering on PrefillEndpoint: refreshedSnapshot still has
        // 0/1.
        dispatcher.finishDispatch(reserved0.immediateDispatch(), snap);
        var resumed = dispatcher.pollReady(1, t0, null, c -> true).ready();
        assertEquals(1, resumed.size());
        assertSame(r1, resumed.get(0).request());
    }

    @Test
    void unavailableWorkerSnapshotExtractsAllEntriesInOriginalArrivalOrder() {
        var endpoint = acceptingPrefill(55L);
        var token1 = mock(PrefillEndpoint.PlannedLoad.class);
        var token2 = mock(PrefillEndpoint.PlannedLoad.class);
        when(endpoint.addPlannedLoad("r2", 100L)).thenReturn(token2);
        when(endpoint.addPlannedLoad("r1", 100L)).thenReturn(token1);
        long now = 1_000_000L;
        var fullSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        55L, 1L, 0L, 1L, 1, true, 1L, 100L, null, 0L, 0L, 0L, 0L, now);
        var unavailableSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        55L, 2L, 0L, 0L, 1, false, 0L, 0L, null, 0L, 0L, 0L, 0L, now + 1L);
        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Immediate(true),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, true),
                        () -> now,
                        true);
        var r1 = request("r1", 10, 1L);
        var r2 = request("r2", 90, 2L);
        enqueue(dispatcher, r2, assignment(endpoint, 55L, 100L, 0L, now), fullSnap, now);
        enqueue(dispatcher, r1, assignment(endpoint, 55L, 100L, 0L, now), fullSnap, now);

        var removed = dispatcher.updateSnapshot(unavailableSnap);
        assertEquals(List.of(r1, r2), removed.stream().map(RemovedEntry::request).toList());
        assertEquals(0, dispatcher.size());
        org.mockito.Mockito.verify(endpoint).addPlannedLoad("r2", 100L);
        org.mockito.Mockito.verify(endpoint).addPlannedLoad("r1", 100L);
        org.mockito.Mockito.verify(endpoint).releasePlannedLoad(token1);
        org.mockito.Mockito.verify(endpoint).releasePlannedLoad(token2);
    }

    @Test
    void immediatePolicyScansPastMoreThanSixtyFourIneligibleSamePriorityRequests() {
        var endpoint = acceptingPrefill(71L);
        long now = 1_000_000L;
        var snap =
                new PrefillEndpoint.SelectionSnapshot(
                        71L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, now);
        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Immediate(true),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, true),
                        () -> now,
                        true);

        for (int i = 1; i <= 70; i++) {
            enqueue(
                    dispatcher,
                    request("ineligible-" + i, 50, i),
                    assignment(endpoint, 71L, 100L, 0L, now),
                    snap,
                    now);
        }
        var eligible = request("eligible-71", 50, 71L);
        var lowerPriority = request("low-72", 10, 72L);
        enqueue(dispatcher, eligible, assignment(endpoint, 71L, 100L, 0L, now), snap, now);
        enqueue(dispatcher, lowerPriority, assignment(endpoint, 71L, 100L, 0L, now), snap, now);

        var polled =
                dispatcher
                        .pollReady(
                                2,
                                now,
                                null,
                                c -> c.request() == eligible || c.request() == lowerPriority)
                        .ready();
        assertEquals(1, polled.size());
        assertSame(eligible, polled.get(0).request());
    }

    @Test
    void pollReadySkipsWorkerQueueWithoutTestingEligibilityWhenHeadBelowMinPriority() {
        var endpoint = acceptingPrefill(72L);
        long now = 1_000_000L;
        var snap =
                new PrefillEndpoint.SelectionSnapshot(
                        72L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, now);
        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Immediate(true),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, true),
                        () -> now,
                        true);

        for (int i = 1; i <= 100; i++) {
            enqueue(
                    dispatcher,
                    request("low-" + i, 20, i),
                    assignment(endpoint, 72L, 100L, 0L, now),
                    snap,
                    now);
        }

        var eligibilityChecks = new AtomicInteger();
        var deferred =
                dispatcher
                        .pollReady(
                                4,
                                now,
                                group -> 80,
                                c -> {
                                    eligibilityChecks.incrementAndGet();
                                    return true;
                                })
                        .ready();
        assertTrue(deferred.isEmpty());
        assertEquals(0, eligibilityChecks.get());

        var resumed = dispatcher.pollReady(2, now, group -> 20, c -> true).ready();
        assertEquals(2, resumed.size());
    }

    @Test
    void immediateReservationSharesMaxConcurrencyBudgetWithQueuedDispatches() {
        var prefill1 = acceptingPrefill(111L);
        var prefill2 = acceptingPrefill(112L);
        long now = 1_000_000L;
        var snap1 =
                new PrefillEndpoint.SelectionSnapshot(
                        111L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, now);
        var snap2 =
                new PrefillEndpoint.SelectionSnapshot(
                        112L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, now);
        var dispatcher =
                new RouteDispatcher(
                        new PrefillDispatchPolicy.Immediate(true),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, true),
                        () -> now,
                        true,
                        1,
                        0L);

        var first =
                dispatcher.admitAssignment(
                        request("imm-1", 50, 1L),
                        assignment(prefill1, 111L, 100L, 0L, now),
                        snap1,
                        true,
                        now);
        assertEquals(RouteDispatcher.Admission.Status.IMMEDIATE, first.status());

        // Second concurrent arrival must respect maxConcurrency=1 and queue instead of taking a
        // second simultaneous 1-hop immediate dispatch.
        var second =
                dispatcher.admitAssignment(
                        request("imm-2", 50, 2L),
                        assignment(prefill2, 112L, 100L, 0L, now),
                        snap2,
                        true,
                        now);
        assertEquals(
                RouteDispatcher.Admission.Status.QUEUED,
                second.status(),
                "1-hop immediate dispatch must share RouteDispatcher.maxConcurrency");
        assertFalse(dispatcher.hasQueuedWithinConcurrency());
        assertTrue(dispatcher.pollReady(4, now, null, c -> true).ready().isEmpty());

        dispatcher.finishDispatch(first.immediateDispatch(), snap1);
        assertTrue(dispatcher.hasQueuedWithinConcurrency());
        var resumed = dispatcher.pollReady(4, now, null, c -> true).ready();
        assertEquals(1, resumed.size());
        assertEquals("imm-2", resumed.getFirst().request().getRequestId());

        // Finishing the queued dispatch frees the shared concurrency slot for another arrival.
        dispatcher.finishDispatch(resumed.getFirst(), snap2);
        var third =
                dispatcher.admitAssignment(
                        request("imm-3", 50, 3L),
                        assignment(prefill1, 111L, 100L, 0L, now),
                        snap1,
                        true,
                        now);
        assertEquals(RouteDispatcher.Admission.Status.IMMEDIATE, third.status());
    }

    @Test
    void admitAssignmentHandlesUnavailableLiveCheckImmediateAndQueuedPaths() {
        var prefill = acceptingPrefill(201L);
        long now = 1_000_000L;
        var openPrefill =
                new PrefillEndpoint.SelectionSnapshot(
                        201L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, now);
        var closedPrefill =
                new PrefillEndpoint.SelectionSnapshot(
                        201L, 2L, 0L, 0L, 4, false, 0L, 0L, null, 0L, 0L, 0L, 0L, now + 1L);
        var dispatcher =
                new RouteDispatcher(
                        new PrefillDispatchPolicy.Immediate(true),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, true),
                        () -> now,
                        true,
                        4,
                        0L);

        var unavailable =
                dispatcher.admitAssignment(
                        request("stale", 50, 1L),
                        assignment(prefill, 201L, 100L, 0L, now),
                        closedPrefill,
                        true,
                        now);
        assertEquals(RouteDispatcher.Admission.Status.TARGET_UNAVAILABLE, unavailable.status());
        assertNull(unavailable.immediateDispatch());

        // Live endpoint closed check catches stale accepting snapshot before enqueueing.
        var stoppedPrefill = mock(PrefillEndpoint.class);
        var stoppedStatus = mock(WorkerStatus.class);
        when(stoppedPrefill.acceptsNewRequests()).thenReturn(false);
        when(stoppedPrefill.getStatus()).thenReturn(stoppedStatus);
        when(stoppedStatus.getGenerationId()).thenReturn(201L);
        assertEquals(
                RouteDispatcher.Admission.Status.TARGET_UNAVAILABLE,
                dispatcher
                        .admitAssignment(
                                request("stale-live", 50, 1L),
                                assignment(stoppedPrefill, 201L, 100L, 0L, now),
                                openPrefill,
                                true,
                                now)
                        .status());

        var queued =
                dispatcher.admitAssignment(
                        request("low", 10, 2L),
                        assignment(prefill, 201L, 100L, 0L, now),
                        openPrefill,
                        false,
                        now);
        assertEquals(RouteDispatcher.Admission.Status.QUEUED, queued.status());
        assertNull(queued.immediateDispatch());

        var polled = dispatcher.pollReady(1, now, null, c -> true).ready();
        assertEquals(1, polled.size());
        dispatcher.finishDispatch(polled.getFirst(), openPrefill);

        var immediate =
                dispatcher.admitAssignment(
                        request("high", 90, 3L),
                        assignment(prefill, 201L, 100L, 0L, now),
                        openPrefill,
                        true,
                        now);
        assertEquals(RouteDispatcher.Admission.Status.IMMEDIATE, immediate.status());
        assertEquals("high", immediate.immediateDispatch().request().getRequestId());
    }

    @Test
    void earliestWakeupNanosAndSnapshotUpdatesHandleTimersAndUnavailableWorkers() {
        var smoothConfig = new PrefillDispatchConfig.SmoothPacingConfig();
        smoothConfig.setBatchTokens(10_000L);
        smoothConfig.setSafetyFloorRatio(0.2);
        smoothConfig.setLeadTimeRatio(0.2);
        smoothConfig.setMinLeadTimeMs(20L);
        smoothConfig.setMaxWaitingRequests(8);

        var prefill1 = acceptingPrefill(301L);
        var prefill2 = acceptingPrefill(302L);
        long t0 = 1_000_000_000L;
        var timedSnap1 =
                new PrefillEndpoint.SelectionSnapshot(
                        301L, 1L, 12_000L, 2L, 8, true, 1L, 2_000L, null, 1L, 0L, 10_000L, 10_000L,
                        t0);
        var timedSnap2 =
                new PrefillEndpoint.SelectionSnapshot(
                        302L, 1L, 12_000L, 2L, 8, true, 1L, 2_000L, null, 1L, 0L, 10_000L, 10_000L,
                        t0);
        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Smooth(smoothConfig, false),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, false),
                        () -> t0,
                        false);

        // No timed queues -> returns fallback directly.
        assertEquals(t0 + 500L, dispatcher.earliestWakeupNanos(t0 + 500L));

        var r1 = request("r1", 50, 1L);
        var r2 = request("r2", 50, 2L);
        enqueue(dispatcher, r2, assignment(prefill2, 302L, 1_000L, 0L, t0), timedSnap2, t0);
        enqueue(dispatcher, r1, assignment(prefill1, 301L, 1_000L, 0L, t0), timedSnap1, t0);

        long expectedWakeup = dispatcher.earliestWakeupNanos(t0 + 60_000_000_000L);
        assertEquals(expectedWakeup, dispatcher.earliestWakeupNanos(expectedWakeup + 1_000_000L));
        assertEquals(t0 + 1L, dispatcher.earliestWakeupNanos(t0 + 1L));

        // Snapshot updates remove both unavailable workers and return their queued requests.
        var closed1 =
                new PrefillEndpoint.SelectionSnapshot(
                        301L, 2L, 0L, 0L, 8, false, 0L, 0L, null, 0L, 0L, 0L, 0L, t0 + 10L);
        var closed2 =
                new PrefillEndpoint.SelectionSnapshot(
                        302L, 2L, 0L, 0L, 8, false, 0L, 0L, null, 0L, 0L, 0L, 0L, t0 + 10L);
        when(prefill1.selectionSnapshot()).thenReturn(closed1);
        when(prefill2.selectionSnapshot()).thenReturn(closed2);

        var active = dispatcher.activeEndpoints();
        assertEquals(2, active.size());
        var removed = new ArrayList<RequestContext>();
        for (var endpoint : active) {
            for (var entry : dispatcher.updateSnapshot(endpoint.selectionSnapshot())) {
                removed.add(entry.request());
            }
        }
        assertEquals(Set.of(r1, r2), Set.copyOf(removed));
        assertEquals(0, dispatcher.size());
    }

    @Test
    void smoothPolicyDoesNotLetLowerPriorityBackfillStarveHigherPriorityHead() {
        var smoothConfig = new PrefillDispatchConfig.SmoothPacingConfig();
        smoothConfig.setBatchTokens(10_000L);
        smoothConfig.setSafetyFloorRatio(0.2);
        smoothConfig.setLeadTimeRatio(0.2);
        smoothConfig.setMinLeadTimeMs(20L);
        smoothConfig.setMaxWaitingRequests(8);

        var prefill = acceptingPrefill(401L);
        long t0 = 1_000_000_000L;
        var rampSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        401L, 1L, 12_000L, 2L, 8, true, 1L, 2_000L, null, 1L, 2_000L, 10_000L,
                        10_000L, t0);
        var dispatcher =
                newDispatcher(
                        new PrefillDispatchPolicy.Smooth(smoothConfig, true),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, true),
                        () -> t0,
                        true);
        var high = request("high-4000", 90, 1L);
        var low = request("low-1000", 10, 2L);
        enqueue(dispatcher, high, assignment(prefill, 401L, 4_000L, 0L, t0), rampSnap, t0);
        enqueue(dispatcher, low, assignment(prefill, 401L, 1_000L, 0L, t0), rampSnap, t0);

        var polled = dispatcher.pollReady(2, t0, null, c -> true).ready();
        assertTrue(
                polled.isEmpty(),
                "lower-priority backfill must not jump ahead of schedulable higher-priority head: "
                        + polled);

        var fullRampSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        401L, 1L, 13_000L, 2L, 8, true, 1L, 3_000L, null, 1L, 10_000L, 10_000L,
                        10_000L, t0);
        var dispatcher2 =
                newDispatcher(
                        new PrefillDispatchPolicy.Smooth(smoothConfig, true),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, true),
                        () -> t0,
                        true);
        enqueue(
                dispatcher2,
                request("high-7500", 90, 1L),
                assignment(prefill, 401L, 7_500L, 0L, t0),
                fullRampSnap,
                t0);
        enqueue(
                dispatcher2,
                request("low-1000", 10, 2L),
                assignment(prefill, 401L, 1_000L, 0L, t0),
                fullRampSnap,
                t0);
        var gated = dispatcher2.pollReady(2, t0, group -> 50, c -> true).ready();
        assertTrue(
                gated.isEmpty(),
                "groupMinPriority must block lower-priority backfill even behind an oversized"
                        + " head");
    }

    @Test
    void queuedBackpressureMetricsStayExactAcrossAllTransitionsAndGroups() {
        var prefillA = acceptingPrefill(701L);
        var prefillB = acceptingPrefill(702L);
        long t0 = 1_000_000_000L;
        long ttlNanos = TimeUnit.MILLISECONDS.toNanos(50L);
        var now = new AtomicLong(t0);
        var snapA =
                new PrefillEndpoint.SelectionSnapshot(
                        701L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, t0);
        var snapB =
                new PrefillEndpoint.SelectionSnapshot(
                        702L, 1L, 0L, 0L, 4, true, 0L, 0L, null, 0L, 0L, 0L, 0L, t0);
        var dispatcher =
                new RouteDispatcher(
                        new PrefillDispatchPolicy.Immediate(true),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, true),
                        now::get,
                        true,
                        8,
                        ttlNanos);

        assertEquals(0, dispatcher.queuedCount(null));
        assertEquals(Integer.MIN_VALUE, dispatcher.highestPriority(null));
        assertEquals(0, dispatcher.queuedCount("groupA"));
        assertEquals(Integer.MIN_VALUE, dispatcher.highestPriority("groupA"));

        // Enqueue entries across groupA and groupB.
        var aLow = request("a-10", 10, 2L);
        var aHigh = request("a-80", 80, 3L);
        var bMid = request("b-50", 50, 4L);
        enqueue(dispatcher, aLow, assignment(prefillA, "groupA", 701L, 100L, 0L, t0), snapA, t0);
        enqueue(dispatcher, aHigh, assignment(prefillA, "groupA", 701L, 100L, 0L, t0), snapA, t0);
        enqueue(dispatcher, bMid, assignment(prefillB, "groupB", 702L, 100L, 0L, t0), snapB, t0);

        assertEquals(3, dispatcher.queuedCount(null));
        assertEquals(80, dispatcher.highestPriority(null));
        assertEquals(2, dispatcher.queuedCount("groupA"));
        assertEquals(80, dispatcher.highestPriority("groupA"));
        assertEquals(1, dispatcher.queuedCount("groupB"));
        assertEquals(50, dispatcher.highestPriority("groupB"));

        // pollReady with groupMinPriority=80 pops aHigh (highest in groupA) and drops groupA
        // highest to 10, global to 50.
        var polled = dispatcher.pollReady(1, t0, group -> 80, c -> true).ready();
        assertEquals(1, polled.size());
        assertSame(aHigh, polled.getFirst().request());
        dispatcher.finishDispatch(polled.getFirst(), snapA);
        assertEquals(2, dispatcher.queuedCount(null));
        assertEquals(50, dispatcher.highestPriority(null));
        assertEquals(1, dispatcher.queuedCount("groupA"));
        assertEquals(10, dispatcher.highestPriority("groupA"));

        // Removing aLow clears groupA completely; worker unavailable clears groupB.
        assertNotNull(dispatcher.remove(aLow));
        assertEquals(0, dispatcher.queuedCount("groupA"));
        assertEquals(Integer.MIN_VALUE, dispatcher.highestPriority("groupA"));
        assertEquals(1, dispatcher.queuedCount(null));
        assertEquals(50, dispatcher.highestPriority(null));

        var closedB =
                new PrefillEndpoint.SelectionSnapshot(
                        702L, 2L, 0L, 0L, 4, false, 0L, 0L, null, 0L, 0L, 0L, 0L, t0 + 1L);
        assertEquals(1, dispatcher.updateSnapshot(closedB).size());
        assertEquals(0, dispatcher.queuedCount(null));
        assertEquals(Integer.MIN_VALUE, dispatcher.highestPriority(null));
        assertEquals(0, dispatcher.queuedCount("groupB"));
        assertEquals(Integer.MIN_VALUE, dispatcher.highestPriority("groupB"));

        // TTL expiration and drain also keep counters exact.
        var expiring = request("a-expire", 40, 5L);
        enqueue(
                dispatcher,
                expiring,
                assignment(prefillA, "groupA", 701L, 100L, 0L, t0),
                snapA,
                t0);
        assertEquals(1, dispatcher.queuedCount(null));
        assertEquals(40, dispatcher.highestPriority(null));
        now.set(t0 + ttlNanos + 1L);
        assertEquals(1, dispatcher.drainExpired(now.get()).size());
        assertEquals(0, dispatcher.queuedCount(null));
        assertEquals(Integer.MIN_VALUE, dispatcher.highestPriority(null));

        var drained = request("a-drain", 60, 6L);
        enqueue(
                dispatcher,
                drained,
                assignment(prefillA, "groupA", 701L, 100L, 0L, now.get()),
                snapA,
                now.get());
        assertEquals(1, dispatcher.queuedCount(null));
        assertEquals(60, dispatcher.highestPriority(null));
        assertEquals(1, dispatcher.drain().size());
        assertEquals(0, dispatcher.queuedCount(null));
        assertEquals(Integer.MIN_VALUE, dispatcher.highestPriority(null));
    }

    @Test
    void assignmentTtlExpiresInSmoothPollReadyAndDrainExpiredWithExactTreeSetRemoval() {
        var smoothConfig = new PrefillDispatchConfig.SmoothPacingConfig();
        smoothConfig.setBatchTokens(10_000L);
        smoothConfig.setSafetyFloorRatio(0.2);
        smoothConfig.setLeadTimeRatio(0.2);
        smoothConfig.setMinLeadTimeMs(20L);
        smoothConfig.setMaxWaitingRequests(8);

        var prefill = acceptingPrefill(601L);
        var token1 = mock(PrefillEndpoint.PlannedLoad.class);
        var token2 = mock(PrefillEndpoint.PlannedLoad.class);
        when(prefill.addPlannedLoad("r-ttl-poll", 9_000L)).thenReturn(token1);
        when(prefill.addPlannedLoad("r-ttl-periodic", 1_000L)).thenReturn(token2);

        long t0 = 1_000_000_000L;
        long ttlNanos = TimeUnit.MILLISECONDS.toNanos(50L);
        var nowNanos = new AtomicLong(t0);
        // Running batch with 0 immediate budget so r-ttl-poll stays paced in SMOOTH.
        var pacedSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        601L, 1L, 12_000L, 2L, 8, true, 1L, 2_000L, null, 1L, 0L, 10_000L, 10_000L,
                        t0);
        var dispatcher =
                new RouteDispatcher(
                        new PrefillDispatchPolicy.Smooth(smoothConfig, true),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, true),
                        nowNanos::get,
                        true,
                        4,
                        ttlNanos);

        var rPoll = request("r-ttl-poll", 50, 1L);
        enqueue(
                dispatcher,
                rPoll,
                assignment(prefill, "groupA", 601L, 9_000L, 0L, t0),
                pacedSnap,
                t0);
        long fallback = t0 + TimeUnit.SECONDS.toNanos(60L);
        assertEquals(t0 + ttlNanos, dispatcher.earliestWakeupNanos(fallback));

        // Advancing to t0 + ttlNanos expires r-ttl-poll directly in pollReady and releases its
        // Prefill PlannedLoad.
        nowNanos.set(t0 + ttlNanos);
        var poll = dispatcher.pollReady(2, nowNanos.get(), null, c -> true);
        assertTrue(poll.ready().isEmpty());
        assertEquals(List.of(rPoll), poll.expired().stream().map(RemovedEntry::request).toList());
        assertEquals(0, dispatcher.size());
        org.mockito.Mockito.verify(prefill).releasePlannedLoad(token1);

        // Queued entry also expires cleanly during drainExpired with group metadata.
        long t1 = t0 + TimeUnit.MILLISECONDS.toNanos(100L);
        nowNanos.set(t1);
        var rPeriodic = request("r-ttl-periodic", 50, 2L);
        enqueue(
                dispatcher,
                rPeriodic,
                assignment(prefill, "groupA", 601L, 1_000L, 0L, t1),
                pacedSnap,
                t1);
        assertTrue(dispatcher.drainExpired(t1 + ttlNanos - 1L).isEmpty());
        var expired = dispatcher.drainExpired(t1 + ttlNanos);
        assertEquals(List.of(rPeriodic), expired.stream().map(RemovedEntry::request).toList());
        assertEquals("groupA", expired.getFirst().group());
        assertEquals(0, dispatcher.size());
        org.mockito.Mockito.verify(prefill).releasePlannedLoad(token2);
    }

    @Test
    void expiryIndexMaintainsExactSizeAcrossRemovePollAndUnavailableWorker() {
        var prefill = acceptingPrefill(701L);
        long t0 = 1_000_000_000L;
        long ttlNanos = TimeUnit.SECONDS.toNanos(60L);
        var openSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        701L, 1L, 0L, 0L, 16, true, 0L, 0L, null, 0L, 0L, 0L, 0L, t0);
        var dispatcher =
                new RouteDispatcher(
                        new PrefillDispatchPolicy.Immediate(true),
                        order(PrefillDispatchConfig.QueueOrder.FIFO, true),
                        () -> t0,
                        true,
                        16,
                        ttlNanos);
        var expiryTracker =
                org.springframework.test.util.ReflectionTestUtils.getField(
                        dispatcher, "expiryTracker");
        var expiryIndex =
                (java.util.Set<?>)
                        org.springframework.test.util.ReflectionTestUtils.getField(
                                expiryTracker, "index");

        var requests = new ArrayList<RequestContext>();
        for (int i = 1; i <= 200; i++) {
            var req = request("r-idx-" + i, 50, i);
            requests.add(req);
            enqueue(dispatcher, req, assignment(prefill, 701L, 100L, 0L, t0 + i), openSnap, t0);
        }
        assertEquals(200, dispatcher.size());
        assertEquals(200, expiryIndex.size());

        // Cancel 100 entries in the middle -> expiryIndex must shrink immediately (zero lazy
        // bloat).
        for (int i = 50; i < 150; i++) {
            assertNotNull(dispatcher.remove(requests.get(i)));
        }
        assertEquals(100, dispatcher.size());
        assertEquals(100, expiryIndex.size());

        // Poll 16 entries -> expiryIndex shrinks immediately again.
        var polled = dispatcher.pollReady(16, t0, null, c -> true).ready();
        assertEquals(16, polled.size());
        assertEquals(84, dispatcher.size());
        assertEquals(84, expiryIndex.size());

        // Worker closes -> remaining 84 entries removed from expiryIndex immediately.
        var closedSnap =
                new PrefillEndpoint.SelectionSnapshot(
                        701L, 2L, 0L, 0L, 16, false, 0L, 0L, null, 0L, 0L, 0L, 0L, t0 + 500L);
        assertEquals(84, dispatcher.updateSnapshot(closedSnap).size());
        assertEquals(0, dispatcher.size());
        assertEquals(0, expiryIndex.size());
    }

    private static RouteDispatcher newDispatcher(
            PrefillDispatchPolicy policy,
            Comparator<RouteDispatcher.DispatchCandidate> order,
            java.util.function.LongSupplier clock,
            boolean priorityOrdering) {
        return new RouteDispatcher(policy, order, clock, priorityOrdering, Integer.MAX_VALUE, 0L);
    }

    private static void enqueue(
            RouteDispatcher dispatcher,
            RequestContext request,
            Assignment assignment,
            PrefillEndpoint.SelectionSnapshot snap,
            long nowNanos) {
        assertEquals(
                RouteDispatcher.Admission.Status.QUEUED,
                dispatcher.admitAssignment(request, assignment, snap, false, nowNanos).status());
    }

    private static Comparator<RouteDispatcher.DispatchCandidate> order(
            PrefillDispatchConfig.QueueOrder queueOrder, boolean priorityOrdering) {
        Comparator<RouteDispatcher.DispatchCandidate> fifo =
                Comparator.comparingLong(c -> c.request().getPlacementSequence());
        Comparator<RouteDispatcher.DispatchCandidate> withinPriority =
                queueOrder == PrefillDispatchConfig.QueueOrder.MIN_COMPUTE
                        ? Comparator.comparingLong(
                                        (RouteDispatcher.DispatchCandidate c) ->
                                                c.assignment().computeTokens())
                                .thenComparing(
                                        Comparator.comparingLong(
                                                        (RouteDispatcher.DispatchCandidate c) ->
                                                                c.assignment().cacheHitTokens())
                                                .reversed())
                                .thenComparing(fifo)
                        : fifo;
        return priorityOrdering
                ? Comparator.comparingInt(
                                (RouteDispatcher.DispatchCandidate c) ->
                                        SchedulingQueue.priority(c.request()))
                        .reversed()
                        .thenComparing(withinPriority)
                : withinPriority;
    }

    private static PrefillEndpoint acceptingPrefill(long generationId) {
        var prefill = mock(PrefillEndpoint.class);
        var status = mock(WorkerStatus.class);
        when(prefill.acceptsNewRequests()).thenReturn(true);
        when(prefill.getStatus()).thenReturn(status);
        when(status.getGenerationId()).thenReturn(generationId);
        return prefill;
    }

    private static Assignment assignment(
            PrefillEndpoint endpoint,
            long generationId,
            long computeTokens,
            long cacheHitTokens,
            long chosenAtNanos) {
        return assignment(
                endpoint, null, generationId, computeTokens, cacheHitTokens, chosenAtNanos);
    }

    private static Assignment assignment(
            PrefillEndpoint endpoint,
            String group,
            long generationId,
            long computeTokens,
            long cacheHitTokens,
            long chosenAtNanos) {
        var selection =
                new PrefillSelectionStrategy.Selection(
                        "127.0.0.1:8080",
                        generationId,
                        computeTokens,
                        cacheHitTokens,
                        cacheHitTokens,
                        cacheHitTokens,
                        null,
                        endpoint,
                        null,
                        null);
        return new Assignment(RoleType.PREFILL, group, group, selection, chosenAtNanos);
    }

    private static RequestContext request(String id, int priority, long seq) {
        var ctx = new RequestContext(new FlexlbConfig());
        ctx.setRequest(Request.builder().requestId(id).seqLen(1000L).blockSize(1L).build());
        ctx.setSchedulingMetadata(SchedulingMetadata.of(priority, null, Long.MAX_VALUE, 50));
        ctx.setPlacementSequence(seq);
        return ctx;
    }
}
