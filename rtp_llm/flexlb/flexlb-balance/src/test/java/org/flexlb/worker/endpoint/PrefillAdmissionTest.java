package org.flexlb.worker.endpoint;

import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.status.TaskInfo;
import org.flexlb.worker.status.TaskPhase;
import org.flexlb.worker.status.WorkerStatusResponse;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Checks atomic request admission, capacity tracking and visibility prediction.
 */
class PrefillAdmissionTest {
    @ParameterizedTest(name = "pending token limit on preplanned route={0}")
    @ValueSource(booleans = {false, true})
    void registrationIncludesIncomingTokensInPendingLimit(boolean preplanned) {
        var endpoint = endpoint(8, 100L);
        try {
            var running = new TaskInfo();
            running.setRequestId("running");
            running.setPhase(TaskPhase.RUNNING);
            running.setInputLength(10L);
            var status = new WorkerStatusResponse();
            status.setAlive(true);
            status.setRunningQueryLen(1);
            status.setRunningTaskInfo(Map.of("running", running));
            EndpointTestSupport.applyStatus(endpoint, status).run();

            // An empty pending queue may accept a single request larger than the limit.
            var oversized =
                    endpoint.tryRegisterSelection(
                            "oversized", endpoint.selectionSnapshot(), 140L, -1L);
            assertEquals(WorkerEndpoint.RegistrationStatus.REGISTERED, oversized.status());
            assertTrue(endpoint.rollbackSelection(oversized.value()));
            var pending =
                    endpoint.tryRegisterSelection(
                            "pending", endpoint.selectionSnapshot(), 90L, -1L);
            assertEquals(WorkerEndpoint.RegistrationStatus.REGISTERED, pending.status());
            var before = endpoint.selectionSnapshot();
            assertEquals(1L, before.runningRequests());
            assertEquals(90L, before.pendingComputeTokens());

            var tooLarge =
                    preplanned
                            ? endpoint.tryRegisterAssignedSelection(
                                    "needs-40", before.generationId(), 40L, -1L)
                            : endpoint.tryRegisterSelection("needs-40", before, 40L, -1L);
            assertEquals(
                    WorkerEndpoint.RegistrationStatus.CAPACITY_FULL,
                    tooLarge.status(),
                    "A busy Prefill with 90 pending tokens has room for only 10 more");
            var after = endpoint.selectionSnapshot();
            assertEquals(90L, after.pendingComputeTokens());
            var fits =
                    preplanned
                            ? endpoint.tryRegisterAssignedSelection(
                                    "needs-10", after.generationId(), 10L, -1L)
                            : endpoint.tryRegisterSelection("needs-10", after, 10L, -1L);
            assertEquals(WorkerEndpoint.RegistrationStatus.REGISTERED, fits.status());
            assertEquals(100L, endpoint.selectionSnapshot().pendingComputeTokens());
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    @Test
    void schedulingCapacityTracksInflightAndEngineRequests() {
        var endpoint = endpoint(128);
        try {
            assertEquals(0L, endpoint.selectionSnapshot().outstandingRequests());
            var before = endpoint.selectionSnapshot();
            var registration = endpoint.tryRegisterSelection("first", before, 0, -1L).value();
            assertEquals(1L, endpoint.selectionSnapshot().outstandingRequests());
            assertTrue(endpoint.selectionSnapshot().resourceVersion() > before.resourceVersion());
            endpoint.rollbackSelection(registration);
            assertEquals(0L, endpoint.selectionSnapshot().outstandingRequests());
            report(endpoint, -1, 127);
            assertEquals(127L, endpoint.selectionSnapshot().outstandingRequests());
            assertFalse(endpoint.selectionSnapshot().admissionBlocked());
            report(endpoint, -1, 128);
            assertEquals(128L, endpoint.selectionSnapshot().outstandingRequests());
            assertTrue(endpoint.selectionSnapshot().admissionBlocked());
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    @Test
    void concurrentZeroCostRequestsStillConsumeOneSlotEach() throws Exception {
        var endpoint = endpoint(1);
        try (var workers = Executors.newFixedThreadPool(2)) {
            var snapshot = endpoint.selectionSnapshot();
            var start = new CountDownLatch(1);
            var first =
                    workers.submit(
                            () -> {
                                assertTrue(start.await(2, TimeUnit.SECONDS));
                                return endpoint.tryRegisterSelection("first", snapshot, 0, -1L);
                            });
            var second =
                    workers.submit(
                            () -> {
                                assertTrue(start.await(2, TimeUnit.SECONDS));
                                return endpoint.tryRegisterSelection("second", snapshot, 0, -1L);
                            });
            start.countDown();
            var a = first.get(2, TimeUnit.SECONDS);
            var b = second.get(2, TimeUnit.SECONDS);
            assertEquals(
                    1,
                    java.util.stream.Stream.of(a, b)
                            .filter(r -> r.status() == WorkerEndpoint.RegistrationStatus.REGISTERED)
                            .count());
            assertEquals(1, endpoint.selectionSnapshot().outstandingRequests());
            assertTrue(endpoint.selectionSnapshot().admissionBlocked());
            assertTrue(endpoint.rollbackSelection(a.value() != null ? a.value() : b.value()));
            assertFalse(endpoint.selectionSnapshot().admissionBlocked());
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    @Test
    void engineRequestsWithoutLocalRecordsConsumeCountCapacity() {
        var endpoint = endpoint(2);
        try {
            report(endpoint, 0, 2);
            assertTrue(endpoint.selectionSnapshot().admissionBlocked());
            report(endpoint, 0, 1);
            assertFalse(endpoint.selectionSnapshot().admissionBlocked());
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    @Test
    void identicalReportsRenewActivityWithoutCapacityNotifications() {
        var endpoint = endpoint(128);
        var changes = new java.util.concurrent.atomic.AtomicInteger();
        var activity = new java.util.concurrent.atomic.AtomicInteger();
        var notifier =
                (CapacityNotifier)
                        org.springframework.test.util.ReflectionTestUtils.getField(
                                endpoint, "capacityNotifier");
        notifier.addListener(ignored -> changes.incrementAndGet());
        try {
            report(endpoint, 0, 0);
            assertEquals(0, changes.get());
            var registration =
                    endpoint.tryRegisterSelection("active", endpoint.selectionSnapshot(), 100, 100)
                            .value();
            assertEquals(
                    WorkerEndpoint.CommitStatus.COMMITTED,
                    endpoint.confirmSelection(
                            registration, event -> activity.incrementAndGet(), 1));
            var task = new org.flexlb.worker.status.TaskInfo();
            task.setRequestId("active");
            task.setInputLength(100);
            task.setPhase(org.flexlb.worker.status.TaskPhase.RUNNING);
            var response = new WorkerStatusResponse();
            response.setAlive(true);
            response.setRunningQueryLen(1);
            response.setRunningTaskInfo(java.util.Map.of("active", task));
            EndpointTestSupport.applyStatus(endpoint, response).run();
            changes.set(0);
            activity.set(0);
            var snapshot = endpoint.selectionSnapshot();
            for (int i = 0; i < 5; i++) EndpointTestSupport.applyStatus(endpoint, response).run();
            assertEquals(0, changes.get());
            assertEquals(5, activity.get());
            org.junit.jupiter.api.Assertions.assertSame(snapshot, endpoint.selectionSnapshot());
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    @Test
    void completionDurationIncludesPrecedingWorkAndIgnoresLaterArrivals() {
        var endpoint = endpoint(128);
        try {
            var first =
                    endpoint.tryRegisterSelection("first", endpoint.selectionSnapshot(), 100, 100)
                            .value();
            var second =
                    endpoint.tryRegisterSelection("second", endpoint.selectionSnapshot(), 200, 200)
                            .value();
            endpoint.tryRegisterSelection("later", endpoint.selectionSnapshot(), 500, 500);
            assertEquals(300L, endpoint.estimatedCompletionDurationMs(second, 1000).orElseThrow());
            endpoint.rollbackSelection(first);
            assertEquals(200L, endpoint.estimatedCompletionDurationMs(second, 1000).orElseThrow());
            report(endpoint, 0, 1);
            assertTrue(endpoint.estimatedCompletionDurationMs(second, 1000).isEmpty());
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    @Test
    void engineWorkCorrectsCacheOverestimatesWithoutDoubleCharging() {
        var endpoint = endpoint(128);
        try {
            var registration =
                    endpoint.tryRegisterSelection("known", endpoint.selectionSnapshot(), 20, -1L)
                            .value();
            endpoint.confirmSelection(registration, ignored -> {}, 1);
            var task = new org.flexlb.worker.status.TaskInfo();
            task.setRequestId("known");
            task.setInputLength(100);
            task.setPrefixLengthValid(true);
            task.setPrefixLength(40);
            task.setPhase(org.flexlb.worker.status.TaskPhase.RUNNING);
            var report = new WorkerStatusResponse();
            report.setAlive(true);
            report.setRunningQueryLen(1);
            report.setRunningTaskInfo(java.util.Map.of("known", task));
            EndpointTestSupport.applyStatus(endpoint, report).run();
            assertEquals(60, endpoint.selectionSnapshot().computeTokens());
            var snapshot = endpoint.selectionSnapshot();
            EndpointTestSupport.applyStatus(endpoint, report).run();
            org.junit.jupiter.api.Assertions.assertSame(snapshot, endpoint.selectionSnapshot());
            task.setPrefixLength(90);
            EndpointTestSupport.applyStatus(endpoint, report).run();
            assertEquals(
                    20,
                    endpoint.selectionSnapshot().computeTokens(),
                    "local charge remains a lower bound");
            task.setPrefixLengthValid(false);
            EndpointTestSupport.applyStatus(endpoint, report).run();
            assertEquals(
                    100,
                    endpoint.selectionSnapshot().computeTokens(),
                    "invalid prefix cannot reduce work");
            task.setInputLength(0);
            EndpointTestSupport.applyStatus(endpoint, report).run();
            assertEquals(
                    20,
                    endpoint.selectionSnapshot().computeTokens(),
                    "missing input retains local estimate");
            task.setInputLength(100);
            EndpointTestSupport.applyStatus(endpoint, report).run();
            assertTrue(endpoint.releaseRequest(registration));
            assertEquals(0, endpoint.selectionSnapshot().computeTokens());
            assertFalse(endpoint.releaseRequest(registration));
            EndpointTestSupport.applyStatus(endpoint, report).run();
            assertEquals(
                    100,
                    endpoint.selectionSnapshot().computeTokens(),
                    "Engine-only work still counts");
            report(endpoint, 0, 0);
            assertEquals(0, endpoint.selectionSnapshot().computeTokens());
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    @Test
    void runningElapsedAndEwmaAdvanceMonotonicallyWhenEngineReportsZeroExecutionTime() {
        var endpoint = endpoint(4);
        var nowMs = new java.util.concurrent.atomic.AtomicLong(1_000L);
        org.springframework.test.util.ReflectionTestUtils.setField(
                endpoint, "clock", (java.util.function.LongSupplier) nowMs::get);
        try {
            var reg =
                    endpoint.tryRegisterSelection("r1", endpoint.selectionSnapshot(), 100L, -1L)
                            .value();
            assertEquals(
                    WorkerEndpoint.CommitStatus.COMMITTED,
                    endpoint.confirmSelection(reg, event -> {}, 1L));

            var task = new org.flexlb.worker.status.TaskInfo();
            task.setRequestId("r1");
            task.setInputLength(100);
            task.setPhase(org.flexlb.worker.status.TaskPhase.RUNNING);
            task.setExecutionTimeMs(0L);
            var report = new WorkerStatusResponse();
            report.setAlive(true);
            report.setRunningQueryLen(1);
            report.setRunningTaskInfo(java.util.Map.of("r1", task));

            // t = 1000ms: first RUNNING heartbeat
            EndpointTestSupport.applyStatus(endpoint, report).run();
            assertEquals(0L, endpoint.selectionSnapshot().runningElapsedMs());

            // t = 1040ms: second RUNNING heartbeat with executionTimeMs still 0 must NOT reset to
            // 0 when a subsequent state change rebuilds the selection snapshot
            nowMs.set(1_040L);
            EndpointTestSupport.applyStatus(endpoint, report).run();
            var reg2 =
                    endpoint.tryRegisterSelection("r2", endpoint.selectionSnapshot(), 10L, -1L)
                            .value();
            assertEquals(40L, endpoint.selectionSnapshot().runningElapsedMs());

            // t = 1070ms: third RUNNING heartbeat
            nowMs.set(1_070L);
            EndpointTestSupport.applyStatus(endpoint, report).run();
            assertTrue(endpoint.releaseRequest(reg2));
            assertEquals(70L, endpoint.selectionSnapshot().runningElapsedMs());

            // t = 1100ms: finished with executionTimeMs=0 must record total 100ms, not 30ms delta
            nowMs.set(1_100L);
            var finished = new org.flexlb.worker.status.TaskInfo();
            finished.setRequestId("r1");
            finished.setInputLength(100);
            finished.setExecutionTimeMs(0L);
            var doneReport = new WorkerStatusResponse();
            doneReport.setAlive(true);
            doneReport.setRunningQueryLen(0);
            doneReport.setFinishedTaskInfo(java.util.Map.of("r1", finished));
            EndpointTestSupport.applyStatus(endpoint, doneReport).run();
            assertEquals(100L, endpoint.selectionSnapshot().ewmaBatchDurationMs());
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    @Test
    void plannedLoadTokenHandsOffAtomicallyOnRegistrationAndIsIdempotentOnRelease() {
        var endpoint = endpoint(4);
        try {
            var token1 = endpoint.addPlannedLoad("req-1", 300L);
            var token2 = endpoint.addPlannedLoad("req-2", 500L);
            assertEquals(800L, endpoint.plannedComputeTokens());

            var registered =
                    endpoint.tryRegisterAssignedSelection(
                            "req-1", endpoint.selectionSnapshot().generationId(), 300L, -1L);
            assertEquals(WorkerEndpoint.RegistrationStatus.REGISTERED, registered.status());
            assertEquals(500L, endpoint.plannedComputeTokens());
            assertFalse(
                    endpoint.releasePlannedLoad(token1),
                    "consumed token must be idempotent on later release");
            assertEquals(500L, endpoint.plannedComputeTokens());

            assertTrue(endpoint.releasePlannedLoad(token2));
            assertFalse(
                    endpoint.releasePlannedLoad(token2),
                    "repeated release must not decrement twice");
            assertEquals(0L, endpoint.plannedComputeTokens());
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    @Test
    void closingPrefillClearsPlannedLoadsAndRejectsSubsequentAddsAndNullRequestId() {
        var endpoint = endpoint(4);
        assertThrows(NullPointerException.class, () -> endpoint.addPlannedLoad(null, 100L));
        var token = endpoint.addPlannedLoad("req-close", 400L);
        assertEquals(400L, endpoint.plannedComputeTokens());

        EndpointTestSupport.closeAndWait(endpoint);
        assertEquals(0L, endpoint.plannedComputeTokens());
        assertFalse(
                endpoint.releasePlannedLoad(token),
                "closed endpoint must have already deactivated existing planned tokens");
        assertSame(
                PrefillEndpoint.PlannedLoad.NONE, endpoint.addPlannedLoad("req-after-close", 200L));
        assertEquals(0L, endpoint.plannedComputeTokens());
    }

    @Test
    void releasingPlannedLoadFromAnotherPrefillGenerationIsRejectedAndLeavesBothIntact() {
        var p1 = endpoint(4);
        var p2 = endpoint(4);
        try {
            var token1 = p1.addPlannedLoad("req-cross-ep", 300L);
            assertEquals(300L, p1.plannedComputeTokens());
            assertEquals(0L, p2.plannedComputeTokens());

            assertThrows(IllegalArgumentException.class, () -> p2.releasePlannedLoad(token1));
            assertEquals(
                    300L,
                    p1.plannedComputeTokens(),
                    "rejected cross-endpoint release must not deactivate original token");
            assertEquals(0L, p2.plannedComputeTokens());

            assertTrue(p1.releasePlannedLoad(token1));
            assertEquals(0L, p1.plannedComputeTokens());
        } finally {
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(p2);
        }
    }

    @Test
    void runningBatchDiscontinuityInvalidatesSnapshotCacheWithoutExtraNotification() {
        var notifier = new CapacityNotifier();
        var notifications = new java.util.concurrent.atomic.AtomicInteger();
        notifier.addListener(ep -> notifications.incrementAndGet());
        var config = new FlexlbConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(4);
        var status = EndpointTestSupport.workerStatus(RoleType.PREFILL, "127.0.0.1", 8080, 8081);
        var endpoint = new PrefillEndpoint(status, config, notifier);
        try {
            var running1 = new org.flexlb.worker.status.TaskInfo();
            running1.setRequestId("ext-1");
            running1.setInputLength(100L);
            running1.setPhase(org.flexlb.worker.status.TaskPhase.RUNNING);
            running1.setExecutionTimeMs(500L);
            var report1 = new WorkerStatusResponse();
            report1.setAlive(true);
            report1.setRunningQueryLen(1);
            report1.setRunningTaskInfo(java.util.Map.of("ext-1", running1));
            EndpointTestSupport.applyStatus(endpoint, report1).run();
            var before = endpoint.selectionSnapshot();
            int notificationsBefore = notifications.get();

            // New running batch with identical count/tokens but reset executionTimeMs (50ms <
            // 500ms).
            var running2 = new org.flexlb.worker.status.TaskInfo();
            running2.setRequestId("ext-2");
            running2.setInputLength(100L);
            running2.setPhase(org.flexlb.worker.status.TaskPhase.RUNNING);
            running2.setExecutionTimeMs(50L);
            var report2 = new WorkerStatusResponse();
            report2.setAlive(true);
            report2.setRunningQueryLen(1);
            report2.setRunningTaskInfo(java.util.Map.of("ext-2", running2));
            EndpointTestSupport.applyStatus(endpoint, report2).run();
            var after = endpoint.selectionSnapshot();

            assertEquals(notificationsBefore, notifications.get());
            assertEquals(before.resourceVersion(), after.resourceVersion());
            assertTrue(
                    after.runningElapsedMs() < 500L,
                    "snapshot cache must refresh on running-batch elapsed discontinuity: "
                            + after.runningElapsedMs());
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    private static PrefillEndpoint endpoint(int limit) {
        return endpoint(limit, null);
    }

    private static PrefillEndpoint endpoint(int limit, Long pendingTokenLimit) {
        var config = new FlexlbConfig();
        var admission = config.getRouter().getRoles().getPrefill().getAdmission();
        admission.setMaxInflightRequests(limit);
        admission.setMaxPendingComputeTokens(pendingTokenLimit);
        var status = EndpointTestSupport.workerStatus(RoleType.PREFILL, "127.0.0.1", 8080, 8081);
        var endpoint = new PrefillEndpoint(status, config, new CapacityNotifier());
        report(endpoint, 0, 0);
        return endpoint;
    }

    private static void report(PrefillEndpoint endpoint, int waiting, int running) {
        var report = new WorkerStatusResponse();
        report.setAlive(true);
        report.setWaitingQueryLen(waiting);
        report.setRunningQueryLen(running);
        EndpointTestSupport.applyStatus(endpoint, report).run();
    }
}
