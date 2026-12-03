package org.flexlb.balance.endpoint;

import org.flexlb.balance.scheduler.RequestExecution;
import org.flexlb.balance.scheduler.ScheduledRequest;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.enums.PriorityPreemptionProgress;
import org.flexlb.enums.TaskPhase;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.OptionalLong;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.ReentrantLock;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class PrefillRequestCapacityTest {
    private final WorkerStatus schedulingWorker = mock(WorkerStatus.class);
    private final ReentrantLock lock = new ReentrantLock();
    private final PrefillState state = new PrefillState(lock,
            PrefillActiveIndex.ordered(16, Comparator.comparing(ScheduledRequest::requestId, org.flexlb.dao.loadbalance.RequestIdOrder.INSTANCE)), () -> { });

    @BeforeEach
    void workerIsAvailable() {
        when(schedulingWorker.isAvailableForScheduling()).thenReturn(true);
    }

    @Test
    void waitingDoesNotConsumeSlotsButPreparedAndCommittedRoutesDo() {
        ScheduledRequest queued = item(1), immediate = item(2), next = item(3);
        assertTrue(enqueue(queued, 0L));
        assertTrue(enqueue(next, 0L));
        var immediateLease = reserve(immediate, 2L).reservation();
        assertNotNull(immediateLease);
        var queuedLease = state.reserveRoute(queued, 10L, 2L).reservation();
        assertNotNull(queuedLease);
        assertFalse(state.routeAvailability(2L, schedulingWorker).isAvailable());
        assertEquals(PrefillState.CapacityStatus.CAPACITY_FULL, state.reserveRoute(next, 10L, 2L).status());
        assertEquals(PrefillState.CapacityStatus.CAPACITY_FULL, reserve(item(4), 2L).status());
        try (var handoff = commit(immediate, immediateLease)) { }
        immediateLease.close();
        assertFalse(state.routeAvailability(2L, schedulingWorker).isAvailable(), "handoff/ACK cannot release inflight work");
        assertTrue(state.terminalizeCommittedItem(immediate.execution()));
        assertFalse(state.terminalizeCommittedItem(immediate.execution()));
        assertTrue(state.routeAvailability(2L, schedulingWorker).isAvailable());
        var nextLease = state.reserveRoute(next, 10L, 2L).reservation();
        assertNotNull(nextLease);
        queuedLease.close();
        queuedLease.close();
        assertTrue(state.routeAvailability(2L, schedulingWorker).isAvailable());
        assertEquals(2L, state.observedRequestCount(), "rollback preserves queued ownership");
        try (var retry = state.reserveRoute(queued, 10L, 2L).reservation()) {
            assertNotNull(retry);
            queuedLease.close();
            assertFalse(state.routeAvailability(2L, schedulingWorker).isAvailable(), "stale lease cannot release the retry");
        }
        nextLease.close();
    }

    @Test
    void concurrentQueuedPreparationsCannotOversellOneSendSlot() throws Exception {
        var queued = new ArrayList<ScheduledRequest>();
        var leases = new ArrayList<PrefillState.RouteReservation>();
        for (int id = 1; id <= 32; id++) {
            ScheduledRequest request = item(id);
            assertTrue(enqueue(request, 0L));
            queued.add(request);
        }
        try (var executor = Executors.newFixedThreadPool(8)) {
            var attempts = new ArrayList<Future<PrefillState.ReservationResult<PrefillState.RouteReservation>>>();
            for (ScheduledRequest request : queued) {
                attempts.add(executor.submit(() -> state.reserveRoute(request, 10L, 1L)));
            }
            for (var attempt : attempts) {
                var result = attempt.get(5, TimeUnit.SECONDS);
                if (result.status() == PrefillState.CapacityStatus.ACQUIRED) {
                    leases.add(result.reservation());
                } else {
                    assertEquals(PrefillState.CapacityStatus.CAPACITY_FULL, result.status());
                }
            }
            assertEquals(1, leases.size());
            assertEquals(32L, state.observedRequestCount());
            leases.forEach(PrefillState.RouteReservation::close);
            assertTrue(state.routeAvailability(1L, schedulingWorker).isAvailable());
        } finally {
            leases.forEach(PrefillState.RouteReservation::close);
        }
    }

    @Test
    void countUnionsUnsentInflightAndEngineRequestsAcrossHandoff() {
        assertTrue(enqueue(item(3), 0L));
        ScheduledRequest local = item(1);
        var registration = reserve(local, 4L).reservation();
        var localObservation = observed(1);
        var foreign = observed(2);
        heartbeat(Map.of("local", localObservation, "foreign", foreign, "duplicate", foreign), 2L);
        assertEquals(3L, state.observedRequestCount(), "unsent, locally prepared, and foreign Engine work");
        try (var handoff = commit(local, registration)) { }
        registration.close();
        heartbeat(Map.of("local", localObservation, "foreign", foreign), 2L);
        assertEquals(3L, state.observedRequestCount(), "handoff and matching Engine observation retain one identity");
        assertFalse(state.canAcceptRequest(3L));
        heartbeat(Map.of("local", localObservation), 1L);
        assertEquals(2L, state.observedRequestCount());
        assertTrue(state.canAcceptRequest(3L));
    }

    @Test
    void scalarEngineWorkIsCountedWithoutInventingIdentity() {
        var registration = reserve(item(1), 4L).reservation();
        heartbeat(Map.of(), 2L);
        assertEquals(3L, state.observedRequestCount(), "unseen local shadow cannot explain unidentified Engine work");
        assertEquals(PrefillState.CapacityStatus.CAPACITY_FULL, reserve(item(2), 3L).status());
        registration.close();
        assertEquals(2L, state.observedRequestCount());
    }

    @Test
    void detailOnlyWorkerStatusAccountsForWaitingAndRunningWithoutTerminalOrOverlayEntries() {
        var inferred = new PrefillState(lock,
                PrefillActiveIndex.ordered(16, Comparator.comparing(ScheduledRequest::requestId, org.flexlb.dao.loadbalance.RequestIdOrder.INSTANCE)),
                System::currentTimeMillis, () -> { }, 3, true);
        var pending = observed(1, TaskPhase.PENDING, PriorityPreemptionProgress.NONE);
        var received = waiting(2L, 0L);
        var allocated = observed(3, TaskPhase.KV_ALLOCATED, PriorityPreemptionProgress.NONE);
        var running = observed(4);
        var overlay = observed(5, TaskPhase.PENDING, PriorityPreemptionProgress.CANCELING);
        var finished = waiting(6L, 0L);
        heartbeat(inferred, Map.of("pending", pending, "received", received, "allocated", allocated,
                "running", running, "running duplicate", running, "overlay", overlay, "finished", finished),
                Map.of("finished attempt", finished), 0L, 0L);

        assertEquals(4L, inferred.observedRequestCount());
        assertFalse(inferred.routeAvailability(8L, schedulingWorker).isAvailable());
        lock.lock();
        try {
            assertEquals(0L, inferred.availableRouteSlotsUnderLock(8L));
        } finally {
            lock.unlock();
        }

        heartbeat(inferred, Map.of("received", received, "running", running), Map.of(), 2L, 3L);
        assertEquals(5L, inferred.observedRequestCount(), "aggregate counts retain unidentified worker work");
        assertFalse(inferred.routeAvailability(5L, schedulingWorker).isAvailable());
        assertTrue(inferred.routeAvailability(6L, schedulingWorker).isAvailable());
    }

    @Test
    void changingLimitCannotReleaseExistingOwners() {
        var first = reserve(item(1), 2L).reservation();
        var second = reserve(item(2), 2L).reservation();
        assertEquals(PrefillState.CapacityStatus.CAPACITY_FULL, reserve(item(3), 1L).status());
        assertEquals(2L, state.observedRequestCount());
        assertFalse(state.canAcceptRequest(1L));
        assertTrue(state.canAcceptRequest(5L));
        first.close();
        assertEquals(PrefillState.CapacityStatus.CAPACITY_FULL, reserve(item(3), 1L).status());
        second.close();
        assertTrue(state.canAcceptRequest(1L));
        assertNotNull(reserve(item(3), 1L).reservation());
    }

    @Test
    void batchRequestCountDoesNotLimitWaitingAndBatchPermitWaitsForLastMember() {
        ScheduledRequest first = item(1), second = item(2);
        assertTrue(enqueue(first, 0L));
        assertTrue(enqueue(second, 0L));
        var generation = new EndpointGenerationLifecycle(() -> { });
        var reservation = state.reserveBatch(first, 10L, 1, generation.tryAcquireHandoff()).reservation();
        try (var handoff = reservation.commit(List.of(first, second), 0L)) { }
        assertFalse(state.batchAvailability(1, schedulingWorker).isAvailable());
        assertTrue(enqueue(item(3), 0L));
        assertTrue(state.terminalizeCommittedItem(first.execution()));
        assertEquals(2L, state.observedRequestCount());
        assertFalse(state.batchAvailability(1, schedulingWorker).isAvailable());
        assertTrue(state.terminalizeCommittedItem(second.execution()));
        assertEquals(1L, state.observedRequestCount());
        assertTrue(state.batchAvailability(1, schedulingWorker).isAvailable());
    }

    @Test
    void staleOwnerCannotReleaseAReusedRequestId() {
        ScheduledRequest previous = item(1);
        var old = reserve(previous, 1L).reservation();
        old.close();
        var current = reserve(item(1), 1L).reservation();
        old.close();
        assertFalse(state.terminalizeCommittedItem(previous.execution()));
        assertEquals(1L, state.observedRequestCount());
        current.close();
        assertEquals(0L, state.observedRequestCount());
    }

    @Test
    void immediateAdmissionChecksCurrentCapacityAfterOtherOwnershipChanges() {
        assertTrue(state.canAcceptRequest(2L));
        assertNotNull(reserve(item(1), 2L).reservation());
        assertNotNull(reserve(item(2), 2L).reservation(),
                "an intervening ownership mutation does not invalidate remaining capacity");
        assertEquals(PrefillState.CapacityStatus.CAPACITY_FULL, reserve(item(3), 2L).status(),
                "the old available snapshot cannot authorize overselling current capacity");
    }

    @Test
    void advisoryReadersDoNotWaitForTheOwnershipLock() throws Exception {
        ScheduledRequest queued = item(1);
        assertTrue(enqueue(queued, 2L));
        try (var reader = Executors.newSingleThreadExecutor()) {
            lock.lock();
            try {
                assertFalse(reader.submit(() -> state.canAcceptRequest(1L)).get(5, TimeUnit.SECONDS));
                assertTrue(reader.submit(() -> state.canAcceptRequest(2L)).get(5, TimeUnit.SECONDS));
                assertTrue(state.terminalizeActiveUnderLock(queued));
                assertTrue(reader.submit(() -> state.canAcceptRequest(1L)).get(5, TimeUnit.SECONDS),
                        "removal publishes capacity before the ownership lock is released");
            } finally {
                lock.unlock();
            }
        }
    }

    @Test
    void concurrentAvailableSnapshotsCannotOversellOneSeat() throws Exception {
        int contenders = 8;
        CountDownLatch selected = new CountDownLatch(contenders);
        CountDownLatch admit = new CountDownLatch(1);
        try (var executor = Executors.newFixedThreadPool(contenders)) {
            List<Future<PrefillState.ReservationResult<PrefillState.RouteReservation>>> attempts = new ArrayList<>();
            for (int i = 0; i < contenders; i++) {
                ScheduledRequest request = item(i + 1);
                attempts.add(executor.submit(() -> {
                    assertTrue(state.canAcceptRequest(1L));
                    selected.countDown();
                    assertTrue(admit.await(5, TimeUnit.SECONDS));
                    return reserve(request, 1L);
                }));
            }
            try {
                assertTrue(selected.await(5, TimeUnit.SECONDS));
            } finally {
                admit.countDown();
            }
            List<PrefillState.RouteReservation> acquired = new ArrayList<>();
            for (var attempt : attempts) {
                var result = attempt.get(5, TimeUnit.SECONDS);
                if (result.reservation() != null) {
                    acquired.add(result.reservation());
                } else {
                    assertEquals(PrefillState.CapacityStatus.CAPACITY_FULL, result.status());
                }
            }
            assertEquals(1, acquired.size());
            assertFalse(state.canAcceptRequest(1L));
            acquired.getFirst().close();
            assertTrue(state.canAcceptRequest(1L));
        }
    }

    @Test
    void summaryCountsUnknownWorkWithoutOverflowAndClearsOnRetirement() {
        var reservation = reserve(item(1), 2L).reservation();
        heartbeat(Map.of(), Long.MAX_VALUE);
        assertFalse(state.canAcceptRequest(Long.MAX_VALUE));
        reservation.close();
        assertFalse(state.canAcceptRequest(Long.MAX_VALUE));
        heartbeat(Map.of(), 0L);
        assertTrue(enqueue(item(2), 1L));
        assertFalse(state.canAcceptRequest(1L));
        state.retireGenerationOwnership();
        assertTrue(state.canAcceptRequest(1L));
        assertFalse(state.canAcceptRequest(0L));
        assertFalse(state.canAcceptRequest(-1L));
    }

    @Test
    void failedQueueInsertionDoesNotConsumePublishedCapacity() {
        var direct = new PrefillState(lock, PrefillActiveIndex.disabled(), () -> { });
        lock.lock();
        try {
            assertThrows(IllegalStateException.class, () -> direct.enqueueActiveUnderLock(item(1), 1L));
            assertTrue(direct.canAcceptRequest(1L));
            assertEquals(0L, direct.observedRequestCount());
        } finally {
            lock.unlock();
        }
    }

    @Test
    void queuedComputeUsesHeartbeatDetailAndRejectsUnmeasuredWaiting() {
        var waiting = new WorkerStatus.TaskObservation("7", 30L, 0L, 100L, 0L, 0L, 0L, 0L, 0L, "", 0L,
                TaskPhase.RECEIVED, 0L, PriorityPreemptionProgress.NONE);
        var overlay = new WorkerStatus.TaskObservation("8", 0L, 0L, 0L, 0L, 0L, 0L, 0L, 0L, "", 0L,
                TaskPhase.PENDING, 0L, PriorityPreemptionProgress.CANCELING);
        heartbeat(Map.of("waiting", waiting, "same request", waiting, "overlay", overlay), 0L);
        assertEquals(70L, state.queuedComputeTokens().orElseThrow(), "detail-only worker and control overlay");
        heartbeat(Map.of("waiting", waiting), 2L);
        assertTrue(state.queuedComputeTokens().isEmpty(), "one waiting request has no detail");
        var noLength = new WorkerStatus.TaskObservation("9", 0L, 0L, 0L, 0L, 0L, 0L, 0L, 0L, "", 0L,
                TaskPhase.RECEIVED, 0L, PriorityPreemptionProgress.NONE);
        heartbeat(Map.of("missing input", noLength), 1L);
        assertTrue(state.queuedComputeTokens().isEmpty());
        heartbeat(Map.of(), 0L, 2L);
        assertEquals(0L, state.queuedComputeTokens().orElseThrow(), "pure running needs no token estimate");

        ScheduledRequest local = item(1);
        when(local.seqLen()).thenReturn(100L);
        when(local.hitCache()).thenReturn(90L);
        var registration = reserve(local, 4L).reservation();
        try (var handoff = commit(local, registration)) { }
        assertTrue(state.queuedComputeTokens().isEmpty(), "unidentified running may include the committed handoff");
        heartbeat(Map.of(), 0L);
        assertEquals(10L, state.queuedComputeTokens().orElseThrow());
        heartbeat(Map.of("local", observed(1)), 0L, 1L);
        assertEquals(0L, state.queuedComputeTokens().orElseThrow());
    }

    @Test
    void queuedComputeSnapshotMovesWorkAcrossStagesWithoutCountingItTwice() {
        ScheduledRequest queued = item(1);
        when(queued.seqLen()).thenReturn(300L);
        when(queued.hitCache()).thenReturn(200L);
        assertTrue(enqueue(queued, 0L));
        assertEquals(new PrefillState.QueuedComputeSnapshot(
                OptionalLong.of(100L), OptionalLong.empty(), OptionalLong.empty(),
                OptionalLong.empty()), state.queuedComputeSnapshot());

        ScheduledRequest dispatched = item(2);
        when(dispatched.seqLen()).thenReturn(100L);
        when(dispatched.hitCache()).thenReturn(90L);
        var registration = reserve(dispatched, 0L).reservation();
        try (var handoff = commit(dispatched, registration)) { }
        var foreign = waiting(3L, 30L);
        heartbeat(Map.of("foreign", foreign), 1L);
        assertQueuedCompute(100L, 10L, 70L);

        heartbeat(Map.of("owned", waiting(2L, 0L), "foreign", foreign), 2L);
        assertQueuedCompute(100L, 0L, 80L);

        heartbeat(Map.of("owned", observed(2), "foreign", foreign), 1L, 1L);
        assertQueuedCompute(100L, 0L, 70L);
    }

    @Test
    void queuedComputeSnapshotKeepsLocalQueueWhenWorkerDetailsAreIncomplete() {
        ScheduledRequest queued = item(1);
        when(queued.seqLen()).thenReturn(100L);
        assertTrue(enqueue(queued, 0L));
        heartbeat(Map.of(), 1L);
        assertEquals(new PrefillState.QueuedComputeSnapshot(
                OptionalLong.of(100L), OptionalLong.of(0L), OptionalLong.empty(),
                OptionalLong.empty()), state.queuedComputeSnapshot());

        ScheduledRequest dispatched = item(2);
        when(dispatched.seqLen()).thenReturn(40L);
        var registration = reserve(dispatched, 0L).reservation();
        try (var handoff = commit(dispatched, registration)) { }
        heartbeat(Map.of(), 0L, 1L);
        assertEquals(new PrefillState.QueuedComputeSnapshot(
                OptionalLong.of(100L), OptionalLong.empty(), OptionalLong.of(0L),
                OptionalLong.empty()), state.queuedComputeSnapshot());
        assertTrue(state.queuedComputeTokens().isEmpty());
    }

    @Test
    void queuedComputeSnapshotUsesExactQueueMembershipForLocalStock() {
        heartbeat(Map.of("earlier", observed(1)), 0L, 1L);
        ScheduledRequest queued = item(1);
        when(queued.seqLen()).thenReturn(100L);
        assertTrue(enqueue(queued, 0L));
        ScheduledRequest direct = item(2);
        when(direct.seqLen()).thenReturn(20L);
        try (var registration = reserve(direct, 0L).reservation()) {
            assertEquals(new PrefillState.QueuedComputeSnapshot(
                    OptionalLong.of(100L), OptionalLong.of(0L), OptionalLong.of(0L),
                    OptionalLong.of(20L)), state.queuedComputeSnapshot());
        }
    }

    @Test
    void queuedComputeSnapshotDoesNotReclassifyAnObservedRequestAsInTransit() {
        ScheduledRequest dispatched = item(2);
        when(dispatched.seqLen()).thenReturn(40L);
        var registration = reserve(dispatched, 0L).reservation();
        try (var handoff = commit(dispatched, registration)) { }
        heartbeat(Map.of("local", waiting(2L, 0L)), 1L);
        assertQueuedCompute(0L, 0L, 40L);

        heartbeat(Map.of(), 0L);
        assertEquals(new PrefillState.QueuedComputeSnapshot(
                OptionalLong.of(0L), OptionalLong.of(0L), OptionalLong.empty(),
                OptionalLong.of(40L)), state.queuedComputeSnapshot());
    }

    private void assertQueuedCompute(long queued, long inTransit, long workerWaiting) {
        assertEquals(new PrefillState.QueuedComputeSnapshot(OptionalLong.of(queued), OptionalLong.of(inTransit),
                OptionalLong.of(workerWaiting), OptionalLong.of(queued + inTransit + workerWaiting)),
                state.queuedComputeSnapshot());
        assertEquals(queued + inTransit + workerWaiting, state.queuedComputeTokens().orElseThrow());
    }

    @Test
    void fullStatusPublishesUnknownCapacityBeforeEndpointNotification() {
        var observation = mock(WorkerStatus.StatusObservation.class);
        var engine = mock(WorkerStatus.EngineObservation.class);
        when(engine.runningTaskList()).thenReturn(Map.of());
        when(engine.waitingQueryLen()).thenReturn(2L);
        when(observation.engine()).thenReturn(engine);
        when(observation.finishedTasks()).thenReturn(Map.of());
        var result = state.reconcileWorkerStatus(observation, unused -> 0L, () -> {
            assertFalse(state.canAcceptRequest(2L));
            assertTrue(state.canAcceptRequest(3L));
        }, () -> { });
        assertNull(result.publicationFailure());
        heartbeat(Map.of(), 1L);
        assertTrue(state.canAcceptRequest(2L));
    }

    private PrefillState.ReservationResult<PrefillState.RouteReservation> reserve(ScheduledRequest item, long limit) {
        return state.reserveUnqueuedRoute(item, 0L, limit);
    }

    private PrefillState.CommittedHandoff commit(ScheduledRequest item, PrefillState.RouteReservation registration) {
        return state.commitRouteGroup(List.of(item), List.of(registration),
                new EndpointGenerationLifecycle(() -> { }).tryAcquireHandoff());
    }

    private boolean enqueue(ScheduledRequest item, long limit) {
        lock.lock();
        try { return state.enqueueActiveUnderLock(item, limit); }
        finally { lock.unlock(); }
    }

    private void heartbeat(Map<String, WorkerStatus.TaskObservation> tasks, long reportedActive) {
        heartbeat(tasks, reportedActive, 0L);
    }

    private void heartbeat(Map<String, WorkerStatus.TaskObservation> tasks, long reportedWaiting, long reportedRunning) {
        heartbeat(state, tasks, Map.of(), reportedWaiting, reportedRunning);
    }

    private static void heartbeat(PrefillState target, Map<String, WorkerStatus.TaskObservation> tasks,
                                  Map<String, WorkerStatus.TaskObservation> finished,
                                  long reportedWaiting, long reportedRunning) {
        var observation = mock(WorkerStatus.StatusObservation.class);
        var engine = mock(WorkerStatus.EngineObservation.class);
        when(engine.runningTaskList()).thenReturn(tasks);
        when(engine.waitingQueryLen()).thenReturn(reportedWaiting);
        when(engine.runningQueryLen()).thenReturn(reportedRunning);
        when(observation.engine()).thenReturn(engine);
        when(observation.runningTasks()).thenReturn(tasks);
        when(observation.finishedTasks()).thenReturn(finished);
        target.reconcileHeartbeat(observation);
    }

    private static WorkerStatus.TaskObservation observed(long id) {
        return observed(id, TaskPhase.RUNNING, PriorityPreemptionProgress.NONE);
    }

    private static WorkerStatus.TaskObservation observed(long id, TaskPhase phase, PriorityPreemptionProgress progress) {
        return new WorkerStatus.TaskObservation(String.valueOf(id), 0L, 0L, 0L, 0L, 0L, 0L, 0L, 0L, "", 0L,
                phase, 0L, progress);
    }

    private static WorkerStatus.TaskObservation waiting(long id, long prefix) {
        return new WorkerStatus.TaskObservation(String.valueOf(id), prefix, 0L, 100L, 0L, 0L, 0L, 0L, 0L, "", 0L,
                TaskPhase.RECEIVED, 0L, PriorityPreemptionProgress.NONE);
    }

    private static ScheduledRequest item(long id) {
        ScheduledRequest item = mock(ScheduledRequest.class);
        when(item.requestId()).thenReturn(String.valueOf(id));
        RequestExecution execution = mock(RequestExecution.class);
        when(execution.requestId()).thenReturn(String.valueOf(id));
        when(item.execution()).thenReturn(execution);
        return item;
    }
}
