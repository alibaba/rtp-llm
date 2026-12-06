package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.schedule.RequestContext.SelectionAttempt;
import org.flexlb.config.ConfigService;
import org.flexlb.config.ConfigTestSupport;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.DecodeResources;
import org.flexlb.worker.endpoint.DecodeResources.Capacity;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.EndpointTestSupport;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.endpoint.WorkerEndpoint.CommitStatus;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.flexlb.worker.status.TaskInfo;
import org.flexlb.worker.status.TaskPhase;
import org.flexlb.worker.status.WorkerStatusResponse;
import org.flexlb.worker.status.WorkerStatusTestSupport;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import static org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Resource assertions use real endpoint ledgers, not invocations of mocked release methods.
 */
class RequestResourceAccountingTest {
    private static final long ID = 101L;
    private static final long HARD_KV = 160L;
    private static final long EXPECTED_KV = 320L;
    private static final long TOTAL_KV = 10_000L;
    private static final long TTL = TimeUnit.HOURS.toMillis(1);

    @Test
    @org.junit.jupiter.api.Timeout(20)
    void deadlineCancelsWhileDirectWorkersAreAtCapacity() throws Exception {
        try (Fixture f = new Fixture()) {
            f.decodeStatus(Map.of("101", task(ID)), Map.of(), TOTAL_KV - HARD_KV);
            int slots = Math.clamp(Runtime.getRuntime().availableProcessors(), 2, 8);
            var started = new java.util.concurrent.CountDownLatch(slots);
            var release = new java.util.concurrent.CountDownLatch(1);
            var threads = new java.util.concurrent.ConcurrentLinkedQueue<Thread>();
            var router =
                    (org.flexlb.balance.strategy.RequestRouteSelector)
                            DeliveryTestSupport.getField(f.scheduler, "router");
            when(router.selectAndRegister(any(), any()))
                    .thenAnswer(
                            call -> {
                                threads.add(Thread.currentThread());
                                started.countDown();
                                RequestProtocolTestSupport.await(release);
                                return org.flexlb.balance.strategy.SelectionResult.rejected(
                                        org.flexlb.balance.request.Response.error(
                                                org.flexlb.worker.endpoint.StrategyErrorType
                                                        .NO_PREFILL_WORKER));
                            });
            try {
                for (int i = 0; i < slots; i++) {
                    SchedulerTestServices.entry(f.requests)
                            .submit(
                                    RequestProtocolTestSupport.context(
                                            f.context.getConfig(), 9900L + i),
                                    () -> {});
                }
                assertTrue(started.await(5, TimeUnit.SECONDS));

                var waiting = RequestProtocolTestSupport.context(f.context.getConfig(), 9990L);
                var cancelled = RequestProtocolTestSupport.context(f.context.getConfig(), 9991L);
                SchedulerTestServices.entry(f.requests).submit(waiting, () -> {});
                var cancelledResponse =
                        SchedulerTestServices.entry(f.requests).submit(cancelled, () -> {});
                f.requests.cancel(cancelled, CancelReason.CLIENT_CANCELLED);
                assertFalse(cancelledResponse.get(5, TimeUnit.SECONDS).isSuccess());

                var token = f.context.deadlines().inactivity();
                assertNotNull(token);
                f.requests.onDeadline(token, System.currentTimeMillis() + TTL + 1000);
                assertTrue(
                        f.cancelSent.await(5, TimeUnit.SECONDS),
                        "Engine cancellation must start while all DIRECT selections are blocked");
                var pending = (Collection<?>) DeliveryTestSupport.getField(f.scheduler, "pending");
                synchronized (pending) {
                    assertEquals(List.of(waiting), List.copyOf(pending));
                }
                assertEquals(slots, threads.size());
                assertTrue(
                        threads.stream()
                                .allMatch(
                                        t ->
                                                !t.isVirtual()
                                                        && t.isDaemon()
                                                        && t.getName()
                                                                .startsWith("flexlb-direct-")));
            } finally {
                release.countDown();
                f.cleanup.complete(EngineGrpcClient.CancelReply.REQUEST_CLEANED);
            }
            SchedulerTestSupport.awaitRequestWork(f.runtime);
            f.runtime.dispatcher.awaitStops();
            SchedulerTestSupport.awaitRequestWork(f.runtime);
            assertEquals(slots + 1, threads.size());
            assertTrue(java.util.Set.copyOf(threads).size() <= slots);
            assertEquals(RequestContext.Phase.CLOSED, f.context.phase());
        }
    }

    @Test
    @org.junit.jupiter.api.Timeout(15)
    void engineReplyDuringCleanupReleasesCapacityAndShutdownWaits() throws Exception {
        try (Fixture f = new Fixture()) {
            f.decodeStatus(Map.of("101", task(ID)), Map.of(), TOTAL_KV - HARD_KV);
            var entered = new java.util.concurrent.CountDownLatch(1);
            var release = new java.util.concurrent.CountDownLatch(1);
            var originalTimer = f.runtime.deadlines();
            var timer = org.mockito.Mockito.spy(originalTimer);
            var first = new java.util.concurrent.atomic.AtomicBoolean(true);
            org.mockito.Mockito.doAnswer(
                            call -> {
                                if (first.getAndSet(false)) {
                                    org.junit.jupiter.api.Assertions.assertThrows(
                                            IllegalStateException.class,
                                            () -> f.tracker.awaitWork());
                                    entered.countDown();
                                    RequestProtocolTestSupport.await(release);
                                }
                                return call.callRealMethod();
                            })
                    .when(timer)
                    .update(org.mockito.ArgumentMatchers.eq(f.context), any());
            SchedulerTestServices.setDependency(f.runtime, "timer", timer);
            var cancel =
                    CompletableFuture.runAsync(
                            () ->
                                    f.requests.cancel(
                                            String.valueOf(ID), CancelReason.CLIENT_CANCELLED));
            var waiter = new Thread(() -> f.tracker.awaitWork());
            try {
                assertTrue(entered.await(5, TimeUnit.SECONDS));
                waiter.start();
                RequestProtocolTestSupport.awaitCondition(
                        () -> waiter.getState() == Thread.State.WAITING);
                f.tracker.onEngineCancelReply(
                        f.context, f.item, EngineGrpcClient.CancelReply.REQUEST_CLEANED);
                assertTrue(waiter.isAlive());
                release.countDown();
                cancel.get(5, TimeUnit.SECONDS);
                waiter.join(5_000);
                assertFalse(waiter.isAlive());
                assertEquals(RequestContext.Phase.CLOSED, f.context.phase());
                assertFalse(f.decode.resourceSnapshot().requests().containsKey(String.valueOf(ID)));
                f.decodeStatus(Map.of(), Map.of(), TOTAL_KV);
                f.assertEmpty();
                f.assertCapacityReusable();
            } finally {
                release.countDown();
                cancel.get(5, TimeUnit.SECONDS);
                waiter.join(5_000);
                SchedulerTestServices.setDependency(f.runtime, "timer", originalTimer);
            }
        }
    }

    @Test
    @org.junit.jupiter.api.Timeout(10)
    void cancellationReturnsBeforeEngineReplyAndRetainsCapacityUntilCleanup() throws Exception {
        try (Fixture f = new Fixture()) {
            f.decodeStatus(Map.of("101", task(ID)), Map.of(), TOTAL_KV - HARD_KV);
            assertNotNull(f.requests.cancel(String.valueOf(ID), CancelReason.CLIENT_CANCELLED));
            assertFalse(f.cleanup.isDone());
            assertTrue(f.cancelSent.await(5, TimeUnit.SECONDS));
            assertEquals(RequestContext.Phase.ENDING, f.context.phase());
            assertEquals(1, f.decode.selectionSnapshot().usage().occupiedRequests());
            f.proveCleanup();
            assertEquals(RequestContext.Phase.CLOSED, f.context.phase());
            assertFalse(f.decode.resourceSnapshot().requests().containsKey(String.valueOf(ID)));
            f.decodeStatus(Map.of(), Map.of(), TOTAL_KV);
            f.assertEmpty();
            f.assertCapacityReusable();
        }
    }

    @Test
    void engineReplyAfterWorkerCleanupDoesNotChangeArchivedRequest() throws Exception {
        try (Fixture f = new Fixture()) {
            f.decodeStatus(Map.of("101", task(ID)), Map.of(), TOTAL_KV - HARD_KV);
            f.requests.cancel(String.valueOf(ID), CancelReason.CLIENT_CANCELLED);
            assertTrue(f.cancelSent.await(5, TimeUnit.SECONDS));
            f.decodeStatus(Map.of(), Map.of("101", task(ID)), TOTAL_KV);
            assertEquals(1, f.prefill.stats().locallyOwnedRequests());
            f.tracker.onEngineCancelReply(
                    f.context, f.item, EngineGrpcClient.CancelReply.REQUEST_CLEANED);
            f.assertEmpty();
            var archived =
                    SchedulerTestSupport.repository(f.requests).getRequestState(String.valueOf(ID));
            assertFalse(SchedulerTestSupport.repository(f.requests).isCurrent(f.context));
            f.proveCleanup();
            assertSame(
                    archived,
                    SchedulerTestSupport.repository(f.requests)
                            .getRequestState(String.valueOf(ID)));
            f.assertCapacityReusable();
        }
    }

    @Test
    @org.junit.jupiter.api.Timeout(10)
    void cancellationRetriesAfterReplyHandlerFailureAndReportsItToSuppliedCallback()
            throws Exception {
        try (Fixture f = new Fixture()) {
            f.decodeStatus(Map.of("101", task(ID)), Map.of(), TOTAL_KV - HARD_KV);
            synchronized (f.context) {
                assertTrue(
                        f.context
                                .activeExecution()
                                .recordCancel(
                                        CancelReason.CLIENT_CANCELLED, System.currentTimeMillis()));
            }
            var replyFailure = new IllegalStateException("reply handling failed");
            var reportedFailure = new CompletableFuture<Throwable>();
            var replies = new java.util.concurrent.atomic.AtomicInteger();
            var stopped =
                    f.runtime.dispatcher.cancelRequest(
                            f.context,
                            f.item,
                            (route, reply) -> {
                                assertSame(f.item, route);
                                if (replies.incrementAndGet() == 1) throw replyFailure;
                                f.tracker.onEngineCancelReply(f.context, route, reply);
                            },
                            reportedFailure::complete);
            assertTrue(f.cancelSent.await(5, TimeUnit.SECONDS));
            f.cleanup.complete(EngineGrpcClient.CancelReply.REQUEST_CLEANED);
            assertSame(replyFailure, reportedFailure.get(5, TimeUnit.SECONDS));
            stopped.get(5, TimeUnit.SECONDS);
            f.runtime.dispatcher.awaitStops();
            assertEquals(2, replies.get());
            f.decodeStatus(Map.of(), Map.of(), TOTAL_KV);
            f.assertEmpty();
        }
    }

    @Test
    void partialCleanupFailureStillReleasesDecodeAndPreservesProgressOnRetry() throws Exception {
        try (Fixture f = new Fixture()) {
            var releaseFailure = new IllegalStateException("Prefill release failed");
            org.mockito.Mockito.doThrow(releaseFailure)
                    .when(f.prefill)
                    .releaseRequest(f.routeReservation);
            synchronized (f.context) {
                var execution = f.context.activeExecution();
                assertTrue(
                        execution.recordCancel(
                                CancelReason.CLIENT_CANCELLED, System.currentTimeMillis()));
                assertTrue(execution.markRemoteCleaned(System.currentTimeMillis()));
            }

            var firstFailure =
                    org.junit.jupiter.api.Assertions.assertThrows(
                            IllegalStateException.class,
                            () ->
                                    org.springframework.test.util.ReflectionTestUtils.invokeMethod(
                                            f.tracker, "reconcileEndingExecution", f.context));
            assertSame(releaseFailure, firstFailure);
            assertEquals(RequestContext.Phase.ENDING, f.context.phase());
            assertFalse(f.decode.resourceSnapshot().requests().containsKey(String.valueOf(ID)));
            assertEquals(0L, f.decode.selectionSnapshot().usage().hardReservedKvTokens());
            assertEquals(0L, f.decode.selectionSnapshot().usage().occupiedRequests());
            long releasedVersion = f.decode.resourceSnapshot().selection().admissionVersion();

            org.mockito.Mockito.doCallRealMethod()
                    .when(f.prefill)
                    .releaseRequest(f.routeReservation);
            org.springframework.test.util.ReflectionTestUtils.invokeMethod(
                    f.tracker, "reconcileEndingExecution", f.context);
            assertEquals(RequestContext.Phase.CLOSED, f.context.phase());
            assertEquals(0, f.prefill.stats().locallyOwnedRequests());
            assertEquals(
                    releasedVersion, f.decode.resourceSnapshot().selection().admissionVersion());
            org.springframework.test.util.ReflectionTestUtils.setField(
                    f.tracker, "processingFailure", null);
        }
    }

    @ParameterizedTest
    @EnumSource(LocalEnd.class)
    void localTerminationReclaimsReservationAndPrefillInflight(LocalEnd end) throws Exception {
        try (Fixture f = new Fixture(true)) {
            f.assertReserved();
            switch (end) {
                case CANCEL -> f.requests.cancel(String.valueOf(ID), CancelReason.CLIENT_CANCELLED);
                case FUTURE_CANCEL -> assertTrue(f.context.getFuture().cancel(false));
                case EXPIRE -> f.expire();
                case SHUTDOWN -> {
                    f.requests.cancel(String.valueOf(ID), CancelReason.SHUTDOWN);
                    assertEquals(
                            RequestLifecycle.RouteCommitResult.Status.CLOSED,
                            f.requests.commitRoute(f.admission, f.item).status());
                    assertTrue(
                            RequestProtocolTestSupport.closeRegistrationAndAwaitScheduling(
                                    f.requests));
                    f.requests.closeRemainingRequestsOnShutdown();
                }
            }
            if (end != LocalEnd.SHUTDOWN) {
                assertEquals(
                        RequestLifecycle.RouteCommitResult.Status.CLOSED,
                        f.requests.commitRoute(f.admission, f.item).status());
            }
            f.assertEmpty();
            f.assertCapacityReusable();
        }
    }

    @ParameterizedTest
    @EnumSource(CancelReason.class)
    void admissionRetainsResourcesUntilItsOwnerCloses(CancelReason reason) throws Exception {
        try (Fixture f = new Fixture(true)) {
            f.assertReserved();
            if (reason == CancelReason.CLIENT_CANCELLED) {
                f.requests.cancel(String.valueOf(ID), reason);
            } else {
                f.expire();
            }
            assertFalse(f.context.getFuture().isDone());
            f.assertReserved();
            assertEquals(
                    RequestLifecycle.RouteCommitResult.Status.CLOSED,
                    f.requests.commitRoute(f.admission, f.item).status());
            f.assertEmpty();
            f.assertCapacityReusable();
        }
    }

    @Test
    void localRollbackCannotReleaseAnEngineOwnerWhoseProjectionHasNotArrived() throws Exception {
        try (Fixture f = new Fixture()) {
            f.decodeStatus(Map.of("101", task(ID)), Map.of(), TOTAL_KV - HARD_KV);
            // DiscoveryEndpoint ownership can advance before its notification reaches the context.
            f.requests.cancel(String.valueOf(ID), CancelReason.CLIENT_CANCELLED);
            SchedulerTestSupport.awaitRequestWork(
                    org.flexlb.balance.schedule.SchedulerTestSupport.runtime(f.requests));
            assertEquals(1, SchedulerTestSupport.repository(f.requests).liveRequestCount());
            assertEquals(RequestContext.Phase.ENDING, f.context.phase());
            assertEquals(1, f.prefill.stats().locallyOwnedRequests());
            assertEquals(0L, f.decode.selectionSnapshot().usage().hardReservedKvTokens());
            assertEquals(1, f.decode.selectionSnapshot().usage().occupiedRequests());
            f.decodeStatus(Map.of(), Map.of("101", task(ID)), TOTAL_KV);
            f.tracker.onEngineCancelReply(
                    f.context, f.item, EngineGrpcClient.CancelReply.REQUEST_CLEANED);
            f.assertEmpty();
            f.assertCapacityReusable();
        }
    }

    private static TaskInfo task(long id) {
        var task = new TaskInfo();
        task.setRequestId(String.valueOf(id));
        task.setInputLength(HARD_KV);
        task.setPhase(TaskPhase.RUNNING);
        return task;
    }

    private static WorkerStatusResponse status(
            RoleType role,
            long version,
            Map<String, TaskInfo> running,
            Map<String, TaskInfo> finished,
            long freeKv) {
        var response = new WorkerStatusResponse();
        response.setRole(role);
        response.setAlive(true);
        response.setStatusVersion(version);
        response.setLatestFinishedVersion(finished.isEmpty() ? 0L : version);
        response.setRunningTaskInfo(running);
        response.setRunningQueryLen((long) running.size());
        response.setFinishedTaskInfo(finished);
        response.setTotalKvCacheTokens(TOTAL_KV);
        response.setAvailableKvCacheTokens(freeKv);
        return response;
    }

    private static void applyStatus(WorkerEndpoint endpoint, WorkerStatusResponse response) {
        var worker = endpoint.getStatus();
        WorkerEndpoint.StatusChange projection;
        worker.lock.lock();
        try {
            projection =
                    endpoint.applyWorkerStatus(
                            worker,
                            worker.prepareStatus(
                                    WorkerStatusTestSupport.freezeStatusResponse(
                                            worker, response)));
        } finally {
            worker.lock.unlock();
        }
        endpoint.publishStatus(projection);
    }

    private enum LocalEnd {
        CANCEL,
        FUTURE_CANCEL,
        EXPIRE,
        SHUTDOWN
    }

    /**
     * Assembles exact P/D registrations and handoff permits to compare accounting before and after lifecycle events.
     */
    private static final class Fixture implements AutoCloseable {
        final RequestScheduler scheduler;
        final RequestLifecycle requests;
        final RouteExecutionTracker tracker;
        final SchedulerTestServices runtime;
        final PrefillEndpoint prefill;
        final DecodeEndpoint decode;
        final RequestContext context;
        final RequestRoute item;
        final DecodeEndpoint.RequestRegistration reservation;
        final PrefillEndpoint.RequestRegistration routeReservation;
        final boolean prefillHandoff;
        final SelectionAttempt admission;
        final DecodeResources.AdmissionCapacity capacity =
                new DecodeResources.AdmissionCapacity(1, 90, 0);

        long version = 1;

        final java.util.concurrent.CompletableFuture<EngineGrpcClient.CancelReply> cleanup =
                new java.util.concurrent.CompletableFuture<>();
        final java.util.concurrent.CountDownLatch cancelSent =
                new java.util.concurrent.CountDownLatch(1);

        Fixture() {
            this(false);
        }

        Fixture(boolean keepAdmissionOpen) {
            var config = SchedulingTestConfig.newConfig();
            config.setScheduler(ConfigTestSupport.direct());
            config.getRequestLifecycle().setInactivityTimeoutMs(TTL);
            ConfigService service = mock(ConfigService.class);
            when(service.loadBalanceConfig()).thenReturn(config);
            var reporter = mock(DeliveryMetricsReporter.class);
            var requestReporter = mock(RequestSchedulerReporter.class);
            requests =
                    SchedulerTestSupport.create(
                            service, reporter, requestReporter, mock(TheoryCacheHitReporter.class));
            scheduler = SchedulerTestServices.scheduler(requests);
            tracker = SchedulerTestServices.executionTracker(requests);
            var channel = mock(EngineGrpcClient.class);
            when(channel.cancelAsync(any(), anyInt(), any(), anyLong()))
                    .thenAnswer(
                            call -> {
                                cancelSent.countDown();
                                return cleanup;
                            });
            org.flexlb.balance.schedule.DeliveryTestSupport.setField(
                    org.flexlb.balance.schedule.SchedulerTestSupport.runtime(requests).dispatcher,
                    "grpcClient",
                    channel);
            var endpoints =
                    new EndpointRegistry(
                            service,
                            reporter,
                            new CapacityNotifier(),
                            org.mockito.Mockito.mock(
                                    org.flexlb.cache.match.CacheAwareService.class));
            runtime = org.flexlb.balance.schedule.SchedulerTestSupport.runtime(requests);
            org.flexlb.balance.schedule.SchedulerTestServices.setDependency(
                    runtime, "endpoints", endpoints);
            var worker = createDiscovered(RoleType.PREFILL, "g", "127.0.0.1", 8080, 8081, "test");
            worker.lock.lock();
            try {
                prefill =
                        org.mockito.Mockito.spy(
                                (PrefillEndpoint)
                                        endpoints
                                                .updateEndpoint(
                                                        worker.getLogicalIpPort(),
                                                        worker,
                                                        worker.prepareStatus(
                                                                WorkerStatusTestSupport
                                                                        .freezeStatusResponse(
                                                                                worker,
                                                                                status(
                                                                                        RoleType
                                                                                                .PREFILL,
                                                                                        1,
                                                                                        Map.of(),
                                                                                        Map.of(),
                                                                                        TOTAL_KV))))
                                                .endpoint());
            } finally {
                worker.lock.unlock();
            }
            decode =
                    EndpointTestSupport.decode(
                            createDiscovered(RoleType.DECODE, "g", "127.0.0.2", 8080, 8081, "test"),
                            capacity);
            decodeStatus(Map.of(), Map.of(), TOTAL_KV);
            {
                var selectedEndpoint = decode;

                reservation =
                        decode.tryRegisterSelection(
                                        String.valueOf(ID),
                                        decode.selectionSnapshot(),
                                        HARD_KV,
                                        EXPECTED_KV,
                                        50)
                                .value();
            }
            assertNotNull(reservation);
            context = RequestProtocolTestSupport.context(config, ID);
            var future = RequestProtocolTestSupport.submitForManualPlacement(requests, context);
            context.setFuture(future);
            item =
                    RequestExecutionTestSupport.registerPrefillRoute(
                            context,
                            prefill,
                            decode,
                            reservation,
                            30_000L,
                            System.currentTimeMillis());
            admission = SchedulerTestSupport.claim(requests, String.valueOf(ID), future);
            assertNotNull(admission);
            routeReservation = item.prefillRegistration();
            assertEquals(
                    CommitStatus.COMMITTED,
                    decode.confirmSelection(
                            reservation,
                            event -> tracker.onWorkerRequestEvent(context, item, event)));
            prefillHandoff =
                    !keepAdmissionOpen
                            && prefill.confirmSelection(
                                            item.prefillRegistration(),
                                            event ->
                                                    tracker.onWorkerRequestEvent(
                                                            context, item, event),
                                            context.getPlacementSequence())
                                    == CommitStatus.COMMITTED;
            if (!keepAdmissionOpen) {
                assertTrue(prefillHandoff);
                assertEquals(
                        org.flexlb.balance.strategy.SelectionResult.Status.SUCCESS,
                        RequestProtocolTestSupport.commitRoute(
                                requests,
                                item,
                                RequestProtocolTestSupport.publication(() -> true)));
                requests.endSelection(admission);
            }
        }

        @Override
        public void close() {
            try {
                requests.endSelection(admission);

                prefill.rollbackSelection(routeReservation);
                SchedulerTestSupport.shutdown(runtime);
            } finally {
                org.flexlb.worker.endpoint.EndpointTestSupport.closeAndWait(decode);
            }
        }

        void assertHandedOff() {
            assertReserved();
            assertEquals(1, decode.selectionSnapshot().usage().occupiedRequests());
            assertFalse(
                    capacity.evaluate(
                                    decode.selectionSnapshot().usage(),
                                    HARD_KV,
                                    EXPECTED_KV,
                                    Capacity.NONE)
                            .isZero());
        }

        void assertReserved() {
            assertEquals(1, SchedulerTestSupport.repository(requests).liveRequestCount());
            assertEquals(1, prefill.stats().locallyOwnedRequests());
            assertEquals(HARD_KV, decode.selectionSnapshot().usage().hardReservedKvTokens());
            assertEquals(
                    EXPECTED_KV, EndpointTestSupport.expectedReservedKv(decode.resourceSnapshot()));
        }

        void assertCapacityReusable() {
            {
                var selectedEndpoint = decode;

                var next =
                        decode.tryRegisterSelection(
                                        String.valueOf(999L),
                                        decode.selectionSnapshot(),
                                        HARD_KV,
                                        EXPECTED_KV,
                                        50)
                                .value();
                assertNotNull(next);
                decode.releaseRequest(next);
            }
            // A second exact request must be able to use the sole Prefill slot too.
            var nextContext = RequestProtocolTestSupport.context(context.getConfig(), 999L);
            nextContext.setFuture(new CompletableFuture<>());
            var next =
                    RequestExecutionTestSupport.registerPrefillRoute(
                            nextContext, prefill, null, null, 1L, System.currentTimeMillis());
            {
                var selectedEndpoint = prefill;

                prefill.rollbackSelection(next.prefillRegistration());
            }
            assertEmpty();
        }

        void assertEmpty() {
            SchedulerTestSupport.awaitRequestWork(
                    org.flexlb.balance.schedule.SchedulerTestSupport.runtime(requests));
            assertEquals(
                    0,
                    SchedulerTestSupport.repository(requests).liveRequestCount(),
                    "request inflight");

            assertEquals(0, prefill.stats().locallyOwnedRequests(), "Prefill inflight");
            assertEquals(0, prefill.stats().locallyOwnedRequests(), "Prefill individual lease");

            var view = decode.resourceSnapshot();
            assertEquals(
                    0,
                    view.selection().usage().hardReservedKvTokens(),
                    "Decode hard KV reservation");
            assertEquals(
                    0,
                    EndpointTestSupport.expectedReservedKv(view),
                    "Decode expected KV reservation");
            assertEquals(
                    0,
                    view.requests().values().stream()
                            .filter(
                                    snapshotRequest ->
                                            !org.flexlb.worker.status.WorkerStatusTestSupport
                                                    .isEngineConfirmed(snapshotRequest.phase()))
                            .count(),
                    "Decode queued ownership");
            assertEquals(
                    0,
                    view.requests().values().stream()
                            .filter(
                                    snapshotRequest ->
                                            snapshotRequest.phase()
                                                    == org.flexlb.worker.status.DecodeTaskPhase
                                                            .ACCEPTED_NOT_RUNNING)
                            .count(),
                    "Decode accepted streams");
            assertEquals(
                    0,
                    view.requests().values().stream()
                            .filter(
                                    snapshotRequest ->
                                            snapshotRequest.phase()
                                                    == org.flexlb.worker.status.DecodeTaskPhase
                                                            .RUNNING)
                            .count(),
                    "Decode running streams");
            assertEquals(0, view.selection().usage().occupiedRequests(), "Decode request capacity");
            assertTrue(
                    view.requests().values().stream()
                                    .filter(
                                            snapshotRequest ->
                                                    !org.flexlb.worker.status
                                                            .WorkerStatusTestSupport
                                                            .isEngineConfirmed(
                                                                    snapshotRequest.phase()))
                                    .count()
                            == 0);
            assertTrue(
                    view.requests().values().stream()
                                    .filter(
                                            snapshotRequest ->
                                                    org.flexlb.worker.status.WorkerStatusTestSupport
                                                            .isEngineConfirmed(
                                                                    snapshotRequest.phase()))
                                    .count()
                            == 0);
        }

        void proveCleanup() throws Exception {
            SchedulerTestSupport.awaitRequestWork(runtime);
            cleanup.complete(EngineGrpcClient.CancelReply.REQUEST_CLEANED);
            runtime.dispatcher.awaitStops();
            SchedulerTestSupport.awaitRequestWork(runtime);
        }

        void expire() {
            if (context.committedRoute() == null) {
                requests.onDeadline(context.deadlines().request(), Long.MAX_VALUE);
                return;
            }
            RequestProtocolTestSupport.expireInactiveRequest(
                    requests,
                    SchedulerTestSupport.repository(requests).findActive(String.valueOf(ID)),
                    System.currentTimeMillis() + TTL + 1);
        }

        void decodeStatus(
                Map<String, TaskInfo> running, Map<String, TaskInfo> finished, long freeKv) {
            applyStatus(decode, status(RoleType.DECODE, version++, running, finished, freeKv));
        }
    }
}
