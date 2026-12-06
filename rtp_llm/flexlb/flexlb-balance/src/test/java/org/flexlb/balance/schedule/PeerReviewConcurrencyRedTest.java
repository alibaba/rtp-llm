package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.queue.OrderedRequestQueue;
import org.flexlb.balance.queue.RouteDispatcher;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.strategy.PrefillSelectionStrategy;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.RoleSelection;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.config.ConfigService;
import org.flexlb.config.ConfigTestSupport;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.CapacityKey;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.DecodeResources;
import org.flexlb.worker.endpoint.EndpointTestSupport;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.status.ServerStatus;
import org.flexlb.worker.status.WorkerStatusResponse;
import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;

import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BiConsumer;
import java.util.function.Consumer;
import java.util.function.Predicate;

import static org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.isNull;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Deterministic regression tests covering peer-reviewed P1/P2 concurrency and lifecycle defects.
 */
class PeerReviewConcurrencyRedTest {
    @Test
    void preemptionNullResumeConcurrentPrefillUnavailableMustNotOrphanRequest() throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new ControllablePreemption();
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                preemption,
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var p1 = prefillEndpoint(config, notifier, "10.0.0.1:8001", "groupA");
        var p2 = prefillEndpoint(config, notifier, "10.0.0.2:8001", "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.0.3:8002", "groupA");
        var d2 = decodeEndpoint(config, notifier, "10.0.0.4:8002", "groupA");
        try {
            var req = request(config, "p1-1-req", 90);
            when(router.usesDispatcher(req)).thenReturn(true);
            when(router.resolvePolicyGroup(req)).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);

            var chooseCalls = new AtomicInteger();
            when(router.choosePrefill(eq(req), eq("groupA")))
                    .thenAnswer(
                            call -> {
                                var chosen = chooseCalls.incrementAndGet() == 1 ? p1 : p2;
                                return SelectionResult.success(
                                        assignment(chosen, "groupA", 100L, System.nanoTime()));
                            });
            when(router.selectAndRegister(
                            eq(req), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call -> {
                                PrefillSelectionStrategy.Assignment assignment =
                                        call.getArgument(2);
                                if (assignment.endpoint() == p1) {
                                    return SelectionResult.blocked(
                                            new CapacityKey(
                                                    RoleType.DECODE, "groupA", d1.ipPort()));
                                }
                                return SelectionResult.success(
                                        commitableRoute(req, p2, d2, "groupA"));
                            });

            var enteredPreemption = new CountDownLatch(1);
            var resumeReturned = new CountDownLatch(1);
            var releaseFinally = new CountDownLatch(1);
            preemption.onStart =
                    (selection, handler) -> {
                        enteredPreemption.countDown();
                        preemption.installWork(
                                selection,
                                () -> {
                                    handler.accept(null);
                                    resumeReturned.countDown();
                                    try {
                                        assertTrue(releaseFinally.await(5, TimeUnit.SECONDS));
                                    } catch (InterruptedException e) {
                                        Thread.currentThread().interrupt();
                                    }
                                });
                    };

            var future = SchedulerTestServices.entry(lifecycle).submit(req);
            assertTrue(enteredPreemption.await(2, TimeUnit.SECONDS));
            preemption.triggerReady();
            assertTrue(resumeReturned.await(2, TimeUnit.SECONDS));

            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(scheduler, "dispatcher");
            RequestProtocolTestSupport.awaitCondition(
                    () -> orderedQueue.contains(req) && !dispatcher.contains(req));

            // P1 becomes unavailable while runTask is still in executing before its finally block.
            EndpointTestSupport.closeAndWait(p1);
            notifier.notifyChanged(p1);

            releaseFinally.countDown();

            var response = future.get(3, TimeUnit.SECONDS);
            assertTrue(
                    response.isSuccess(),
                    "Request must recover onto P2 instead of being orphaned: "
                            + response.getErrorMessage());
        } finally {
            closeAndShutdown(lifecycle, p1, p2, d1, d2);
        }
    }

    @Test
    void decodeClosingBeforeCommitRegistrationCheckMustRetryInsteadOfOrphaningQueuedRequest()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var scheduler =
                SchedulerTestSupport.create(
                        configService,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        mock(TheoryCacheHitReporter.class),
                        router,
                        RequestPreemptionTestSupport.mock(),
                        notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var p1 = prefillEndpoint(config, notifier, "10.0.1.1:8001", "groupA");
        var d1 = mockDecodeClosingBeforeRegistrationCheck("10.0.1.2:8002", "groupA");
        var d2 = decodeEndpoint(config, notifier, "10.0.1.3:8002", "groupA");
        try {
            var req = request(config, "p1-2-queue", 70);

            when(router.usesDispatcher(req)).thenReturn(true);
            when(router.resolvePolicyGroup(req)).thenReturn("groupA");
            when(router.choosePrefill(eq(req), eq("groupA")))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime())));
            var attempts = new AtomicInteger();
            when(router.selectAndRegister(
                            eq(req), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call ->
                                    attempts.incrementAndGet() == 1
                                            ? SelectionResult.success(
                                                    commitableRoute(req, p1, d1, "groupA"))
                                            : SelectionResult.success(
                                                    commitableRoute(req, p1, d2, "groupA")));

            var response =
                    SchedulerTestServices.entry(lifecycle).submit(req).get(3, TimeUnit.SECONDS);
            assertTrue(
                    response.isSuccess(),
                    "Queued request must retry onto healthy D2 instead of orphaning on CLOSED: "
                            + response.getErrorMessage());
            assertTrue(attempts.get() >= 2);
        } finally {
            closeAndShutdown(lifecycle, p1, d2);
        }
    }

    @Test
    void decodeClosingBeforeCommitRegistrationCheckMustRetryDirectInsteadOfReportingCancelled()
            throws Exception {
        var config = SchedulingTestConfig.newConfig();
        config.setScheduler(ConfigTestSupport.direct());
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var scheduler =
                SchedulerTestSupport.create(
                        configService,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        mock(TheoryCacheHitReporter.class),
                        router,
                        RequestPreemptionTestSupport.mock(),
                        notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var p1 = prefillEndpoint(config, notifier, "10.0.2.1:8001", "groupA");
        var d1 = mockDecodeClosingBeforeRegistrationCheck("10.0.2.2:8002", "groupA");
        var d2 = decodeEndpoint(config, notifier, "10.0.2.3:8002", "groupA");
        try {
            var req = request(config, "p1-2-direct", 70);

            when(router.resolvePolicyGroup(req)).thenReturn("groupA");
            var attempts = new AtomicInteger();
            when(router.selectAndRegister(eq(req), eq("groupA")))
                    .thenAnswer(
                            call ->
                                    attempts.incrementAndGet() == 1
                                            ? SelectionResult.success(
                                                    commitableRoute(req, p1, d1, "groupA"))
                                            : SelectionResult.success(
                                                    commitableRoute(req, p1, d2, "groupA")));

            var response =
                    SchedulerTestServices.entry(lifecycle).submit(req).get(3, TimeUnit.SECONDS);
            assertTrue(
                    response.isSuccess(),
                    "DIRECT request must retry onto D2 instead of returning REQUEST_CANCELLED: "
                            + response.getCode()
                            + " "
                            + response.getErrorMessage());
            assertEquals(2, attempts.get());
        } finally {
            closeAndShutdown(lifecycle, p1, d2);
        }
    }

    @Test
    void highPriorityPreemptionSuccessMustWakeLowerPrioritySameGroupWaiterImmediately()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new ControllablePreemption();
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                preemption,
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var p1 = prefillEndpoint(config, notifier, "10.0.3.1:8001", "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.3.2:8002", "groupA");
        var d2 = decodeEndpoint(config, notifier, "10.0.3.3:8002", "groupA");
        try {
            var high = request(config, "p2-2-high", 90);
            var low = request(config, "p2-2-low", 30);

            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime())));
            when(router.selectAndRegister(
                            eq(high), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(RoleType.DECODE, "groupA", d1.ipPort())));
            when(router.selectAndRegister(eq(high), eq("groupA"), any(RoleSelection.class)))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            commitableRoute(high, p1, d1, "groupA")));
            when(router.selectAndRegister(
                            eq(low), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            commitableRoute(low, p1, d2, "groupA")));

            var highInPreemption = new CountDownLatch(1);
            preemption.onStart =
                    (selection, handler) -> {
                        preemption.installWork(
                                selection,
                                () ->
                                        handler.accept(
                                                RoleSelection.decode(
                                                        d1,
                                                        d1.selectionSnapshot().topology(),
                                                        new DecodeEndpoint.RequestRegistration(
                                                                d1.getStatus().getGenerationId(),
                                                                high.getRequestId()))));
                        highInPreemption.countDown();
                    };

            var highFuture = SchedulerTestServices.entry(lifecycle).submit(high);
            assertTrue(highInPreemption.await(2, TimeUnit.SECONDS));

            var lowFuture = SchedulerTestServices.entry(lifecycle).submit(low);
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
                        lock.lock();
                        try {
                            return orderedQueue.isParked(low);
                        } finally {
                            lock.unlock();
                        }
                    });

            // High-priority preemption succeeds without firing any extra Decode capacity event.
            preemption.triggerReady();

            assertTrue(highFuture.get(3, TimeUnit.SECONDS).isSuccess());
            assertTrue(
                    lowFuture.get(3, TimeUnit.SECONDS).isSuccess(),
                    "Lower-priority waiter must wake immediately once high-priority preemption"
                            + " lifts the Decode barrier (without waiting 60s for periodic check)");
        } finally {
            closeAndShutdown(lifecycle, p1, d1, d2);
        }
    }

    @Test
    void addPlannedLoadDuplicateRequestIdMustNotDoubleCountPlannedComputeTokens() {
        var config = priorityQueueConfig(60_000L);
        var prefill = prefillEndpoint(config, new CapacityNotifier(), "10.0.4.1:8001", "groupA");
        var first = prefill.addPlannedLoad("dup-req", 1_000L);
        var second = prefill.addPlannedLoad("dup-req", 1_500L);
        assertEquals(
                1_500L,
                prefill.plannedComputeTokens(),
                "Duplicate addPlannedLoad for the same requestId must replace and release prior"
                        + " planned tokens");
        var reg = prefill.tryRegisterSelection("dup-req", prefill.selectionSnapshot(), 1_500L, -1L);
        assertEquals(WorkerEndpoint.RegistrationStatus.REGISTERED, reg.status());
        assertEquals(0L, prefill.plannedComputeTokens());
        prefill.releasePlannedLoad(first);
        prefill.releasePlannedLoad(second);
        assertEquals(0L, prefill.plannedComputeTokens());
    }

    @Test
    void preemptionNullResumeConcurrentTtlExpiryMustNotOrphanRequest() throws Exception {
        var config = priorityQueueConfig(20L);
        config.queueScheduler().getPrefillDispatch().setAssignmentTtlMs(150L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new ControllablePreemption();
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                preemption,
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var p1 = prefillEndpoint(config, notifier, "10.0.5.1:8001", "groupA");
        var p2 = prefillEndpoint(config, notifier, "10.0.5.2:8001", "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.5.3:8002", "groupA");
        var d2 = decodeEndpoint(config, notifier, "10.0.5.4:8002", "groupA");
        try {
            var req = request(config, "p1-1-ttl-req", 90);
            when(router.usesDispatcher(req)).thenReturn(true);
            when(router.resolvePolicyGroup(req)).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);

            var chooseCalls = new AtomicInteger();
            when(router.choosePrefill(eq(req), eq("groupA")))
                    .thenAnswer(
                            call -> {
                                var chosen = chooseCalls.incrementAndGet() == 1 ? p1 : p2;
                                return SelectionResult.success(
                                        assignment(chosen, "groupA", 100L, System.nanoTime()));
                            });
            when(router.selectAndRegister(
                            eq(req), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call -> {
                                PrefillSelectionStrategy.Assignment assignment =
                                        call.getArgument(2);
                                if (assignment.endpoint() == p1) {
                                    return SelectionResult.blocked(
                                            new CapacityKey(
                                                    RoleType.DECODE, "groupA", d1.ipPort()));
                                }
                                return SelectionResult.success(
                                        commitableRoute(req, p2, d2, "groupA"));
                            });

            var enteredPreemption = new CountDownLatch(1);
            var resumeReturned = new CountDownLatch(1);
            var releaseFinally = new CountDownLatch(1);
            preemption.onStart =
                    (selection, handler) -> {
                        enteredPreemption.countDown();
                        preemption.installWork(
                                selection,
                                () -> {
                                    handler.accept(null);
                                    resumeReturned.countDown();
                                    try {
                                        assertTrue(releaseFinally.await(5, TimeUnit.SECONDS));
                                    } catch (InterruptedException e) {
                                        Thread.currentThread().interrupt();
                                    }
                                });
                    };

            var future = SchedulerTestServices.entry(lifecycle).submit(req);
            assertTrue(enteredPreemption.await(2, TimeUnit.SECONDS));
            preemption.triggerReady();
            assertTrue(resumeReturned.await(2, TimeUnit.SECONDS));

            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(scheduler, "dispatcher");
            RequestProtocolTestSupport.awaitCondition(
                    () -> orderedQueue.contains(req) && !dispatcher.contains(req));

            // Keep runTask inside executing across the TTL interval; once released, req must
            // recover cleanly onto P2 instead of being orphaned.
            Thread.sleep(60L);
            releaseFinally.countDown();

            var response = future.get(3, TimeUnit.SECONDS);
            assertTrue(
                    response.isSuccess(),
                    "TTL-expired Stage-2 request must recover onto P2 instead of being orphaned: "
                            + response.getErrorMessage());
            assertTrue(chooseCalls.get() >= 2);
        } finally {
            closeAndShutdown(lifecycle, p1, p2, d1, d2);
        }
    }

    @Test
    void decodeInvalidRegistrationRetriesWhenUnavailableAndRejectsWhenAvailable() throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var scheduler =
                SchedulerTestSupport.create(
                        configService,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        mock(TheoryCacheHitReporter.class),
                        router,
                        RequestPreemptionTestSupport.mock(),
                        notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var p1 = prefillEndpoint(config, notifier, "10.0.6.1:8001", "groupA");
        var dClosed = mockDecodeInvalidRegistration("10.0.6.2:8002", "groupA", false);
        var dHealthy = decodeEndpoint(config, notifier, "10.0.6.3:8002", "groupA");
        var dInvalidWhileOpen = mockDecodeInvalidRegistration("10.0.6.4:8002", "groupA", true);
        try {
            var retryReq = request(config, "p1-2-invalid-unavailable", 80);
            var rejectReq = request(config, "p1-2-invalid-available", 80);

            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime())));

            var retryAttempts = new AtomicInteger();
            when(router.selectAndRegister(
                            eq(retryReq),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call ->
                                    retryAttempts.incrementAndGet() == 1
                                            ? SelectionResult.success(
                                                    commitableRoute(
                                                            retryReq, p1, dClosed, "groupA"))
                                            : SelectionResult.success(
                                                    commitableRoute(
                                                            retryReq, p1, dHealthy, "groupA")));

            var rejectAttempts = new AtomicInteger();
            when(router.selectAndRegister(
                            eq(rejectReq),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call -> {
                                rejectAttempts.incrementAndGet();
                                return SelectionResult.success(
                                        commitableRoute(
                                                rejectReq, p1, dInvalidWhileOpen, "groupA"));
                            });

            var retryResponse =
                    SchedulerTestServices.entry(lifecycle)
                            .submit(retryReq)
                            .get(3, TimeUnit.SECONDS);
            assertTrue(
                    retryResponse.isSuccess(),
                    "INVALID_REGISTRATION on unavailable Decode must retry onto healthy D2: "
                            + retryResponse.getErrorMessage());
            assertTrue(retryAttempts.get() >= 2);

            var rejectResponse =
                    SchedulerTestServices.entry(lifecycle)
                            .submit(rejectReq)
                            .get(3, TimeUnit.SECONDS);
            assertFalse(rejectResponse.isSuccess());
            assertEquals(
                    StrategyErrorType.DISPATCH_FAILED.getErrorCode(), rejectResponse.getCode());
            assertEquals(1, rejectAttempts.get());
        } finally {
            closeAndShutdown(lifecycle, p1, dHealthy);
        }
    }

    @Test
    void queuedClosedSelectionResultOnStillOpenDispatchedRequestMustRestoreToMainQueue()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var scheduler =
                SchedulerTestSupport.create(
                        configService,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        mock(TheoryCacheHitReporter.class),
                        router,
                        RequestPreemptionTestSupport.mock(),
                        notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var p1 = prefillEndpoint(config, notifier, "10.0.7.1:8001", "groupA");
        var p2 = prefillEndpoint(config, notifier, "10.0.7.2:8001", "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.7.3:8002", "groupA");
        try {
            var req = request(config, "p1-2-closed-open", 80);
            when(router.usesDispatcher(req)).thenReturn(true);
            when(router.resolvePolicyGroup(req)).thenReturn("groupA");
            var chooseCalls = new AtomicInteger();
            when(router.choosePrefill(eq(req), eq("groupA")))
                    .thenAnswer(
                            call -> {
                                var chosen = chooseCalls.incrementAndGet() == 1 ? p1 : p2;
                                return SelectionResult.success(
                                        assignment(chosen, "groupA", 100L, System.nanoTime()));
                            });
            var selectCalls = new AtomicInteger();
            when(router.selectAndRegister(
                            eq(req), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call ->
                                    selectCalls.incrementAndGet() == 1
                                            ? SelectionResult.closed()
                                            : SelectionResult.success(
                                                    commitableRoute(req, p2, d1, "groupA")));

            var response =
                    SchedulerTestServices.entry(lifecycle).submit(req).get(3, TimeUnit.SECONDS);
            assertTrue(
                    response.isSuccess(),
                    "Still-open dispatched request receiving CLOSED must restore to main queue: "
                            + response.getErrorMessage());
            assertTrue(chooseCalls.get() >= 2);
            assertTrue(selectCalls.get() >= 2);
        } finally {
            closeAndShutdown(lifecycle, p1, p2, d1);
        }
    }

    @Test
    void
            failBeforeCommitDuringActivePreemptionMustCancelPreemptionAndArchiveAfterSelectionFinishes()
                    throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new ControllablePreemption();
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                preemption,
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var p1 = prefillEndpoint(config, notifier, "10.0.8.1:8001", "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.8.2:8002", "groupA");
        try {
            var req = request(config, "p2-1-fail-before-commit", 90);
            when(router.usesDispatcher(req)).thenReturn(true);
            when(router.resolvePolicyGroup(req)).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(eq(req), eq("groupA")))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime())));
            when(router.selectAndRegister(
                            eq(req), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(RoleType.DECODE, "groupA", d1.ipPort())));

            var enteredPreemption = new CountDownLatch(1);
            var activeSelection = new AtomicReference<RequestContext.SelectionAttempt>();
            var activeHandler = new AtomicReference<Consumer<RoleSelection>>();
            preemption.onStart =
                    (selection, handler) -> {
                        activeSelection.set(selection);
                        activeHandler.set(handler);
                        preemption.installWork(selection, () -> handler.accept(null));
                        enteredPreemption.countDown();
                    };

            var future = SchedulerTestServices.entry(lifecycle).submit(req);
            assertTrue(enteredPreemption.await(2, TimeUnit.SECONDS));
            assertNotNull(activeSelection.get());

            lifecycle.failBeforeCommit(
                    req,
                    Response.buildErrorResponse(
                            StrategyErrorType.DISPATCH_FAILED, "forced pre-commit failure"));

            assertTrue(
                    preemption.cancelledCount(req) >= 1,
                    "failBeforeCommit during active selection must immediately remove the request"
                            + " from the scheduler and cancel pending preemption");
            assertFalse(req.canPublishRoute(activeSelection.get()));

            // Complete the abandoned selection callback and verify clean archival and error reply.
            activeHandler.get().accept(null);

            var response = future.get(3, TimeUnit.SECONDS);
            assertFalse(response.isSuccess());
            assertEquals(StrategyErrorType.DISPATCH_FAILED.getErrorCode(), response.getCode());
            assertEquals("forced pre-commit failure", response.getErrorMessage());
            RequestProtocolTestSupport.awaitCondition(
                    () -> req.phase() == RequestContext.Phase.CLOSED);
        } finally {
            closeAndShutdown(lifecycle, p1, d1);
        }
    }

    @Test
    void highPriorityPreemptionSuccessMustWakeDispatcherInPlaceBlockedLowerPriorityWaiter()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new ControllablePreemption();
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                preemption,
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var p1 = prefillEndpoint(config, notifier, "10.0.9.1:8001", "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.9.2:8002", "groupA");
        var d2 = decodeEndpoint(config, notifier, "10.0.9.3:8002", "groupA");
        try {
            var low = request(config, "p2-2-dispatcher-low", 30);
            var high = request(config, "p2-2-dispatcher-high", 90);
            preemption.acceptStart = req -> req == high;

            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime())));

            var lowAttempts = new AtomicInteger();
            when(router.selectAndRegister(
                            eq(low), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call ->
                                    lowAttempts.incrementAndGet() == 1
                                            ? SelectionResult.blocked(
                                                    new CapacityKey(
                                                            RoleType.DECODE, "groupA", d1.ipPort()))
                                            : SelectionResult.success(
                                                    commitableRoute(low, p1, d2, "groupA")));
            when(router.selectAndRegister(
                            eq(high), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(RoleType.DECODE, "groupA", d1.ipPort())));
            when(router.selectAndRegister(eq(high), eq("groupA"), any(RoleSelection.class)))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            commitableRoute(high, p1, d1, "groupA")));

            var highInPreemption = new CountDownLatch(1);
            preemption.onStart =
                    (selection, handler) -> {
                        preemption.installWork(
                                selection,
                                () ->
                                        handler.accept(
                                                RoleSelection.decode(
                                                        d1,
                                                        d1.selectionSnapshot().topology(),
                                                        new DecodeEndpoint.RequestRegistration(
                                                                d1.getStatus().getGenerationId(),
                                                                high.getRequestId()))));
                        highInPreemption.countDown();
                    };

            var lowFuture = SchedulerTestServices.entry(lifecycle).submit(low);
            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(scheduler, "dispatcher");
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(low) && !dispatcher.contains(low);
                        } finally {
                            lock.unlock();
                        }
                    });

            var highFuture = SchedulerTestServices.entry(lifecycle).submit(high);
            assertTrue(highInPreemption.await(2, TimeUnit.SECONDS));

            preemption.triggerReady();

            assertTrue(highFuture.get(3, TimeUnit.SECONDS).isSuccess());
            assertTrue(
                    lowFuture.get(3, TimeUnit.SECONDS).isSuccess(),
                    "In-place RouteDispatcher Decode waiter must wake immediately once"
                            + " high-priority preemption lifts the barrier");
        } finally {
            closeAndShutdown(lifecycle, p1, d1, d2);
        }
    }

    @Test
    void unpinnedHighPriorityPreemptionSuccessMustWakePinnedLowerPriorityDecodeWaiter()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new ControllablePreemption();
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                preemption,
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var p1 = prefillEndpoint(config, notifier, "10.0.10.1:8001", "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.10.2:8002", "groupA");
        var d2 = decodeEndpoint(config, notifier, "10.0.10.3:8002", "groupA");
        try {
            var high = request(config, "p2-2-unpinned-high-preempt", 90);
            var low = request(config, "p2-2-pinned-low-waiter", 30);

            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.resolvePolicyGroup(high)).thenReturn(null);
            when(router.resolvePolicyGroup(low)).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(eq(high), isNull()))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime())));
            when(router.choosePrefill(eq(low), eq("groupA")))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime())));
            when(router.selectAndRegister(
                            eq(high), isNull(), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(RoleType.DECODE, "groupA", d1.ipPort())));
            when(router.selectAndRegister(eq(high), isNull(), any(RoleSelection.class)))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            commitableRoute(high, p1, d1, "groupA")));
            when(router.selectAndRegister(
                            eq(low), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            commitableRoute(low, p1, d2, "groupA")));

            var highInPreemption = new CountDownLatch(1);
            preemption.onStart =
                    (selection, handler) -> {
                        preemption.installWork(
                                selection,
                                () ->
                                        handler.accept(
                                                RoleSelection.decode(
                                                        d1,
                                                        d1.selectionSnapshot().topology(),
                                                        new DecodeEndpoint.RequestRegistration(
                                                                d1.getStatus().getGenerationId(),
                                                                high.getRequestId()))));
                        highInPreemption.countDown();
                    };

            var highFuture = SchedulerTestServices.entry(lifecycle).submit(high);
            assertTrue(highInPreemption.await(2, TimeUnit.SECONDS));

            var lowFuture = SchedulerTestServices.entry(lifecycle).submit(low);
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(low);
                        } finally {
                            lock.unlock();
                        }
                    });

            preemption.triggerReady();

            assertTrue(highFuture.get(3, TimeUnit.SECONDS).isSuccess());
            assertTrue(
                    lowFuture.get(3, TimeUnit.SECONDS).isSuccess(),
                    "Pinned lower-priority Decode waiter must wake immediately once an unpinned"
                            + " high-priority preemption completes");
        } finally {
            closeAndShutdown(lifecycle, p1, d1, d2);
        }
    }

    @Test
    void unpinnedLowPriorityWaiterCancelMustNotSpuriouslyWakeHigherPriorityDecodeWaiter()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                RequestPreemptionTestSupport.mock(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var d1 = decodeEndpoint(config, notifier, "10.0.11.1:8002", "groupA");
        try {
            var low = request(config, "p2-2-unpinned-cancel-low", 20);
            var high = request(config, "p2-2-unpinned-parked-high", 90);

            when(router.usesDispatcher(any())).thenReturn(false);
            when(router.resolvePolicyGroup(any())).thenReturn(null);
            when(router.blockedEndpoint(any())).thenReturn(d1);

            var highAttempts = new AtomicInteger();
            when(router.selectAndRegister(eq(low), isNull()))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(RoleType.DECODE, "groupA", d1.ipPort())));
            when(router.selectAndRegister(eq(high), isNull()))
                    .thenAnswer(
                            call -> {
                                highAttempts.incrementAndGet();
                                return SelectionResult.blocked(
                                        new CapacityKey(RoleType.DECODE, "groupA", d1.ipPort()));
                            });

            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            var executing = (Map<?, ?>) ReflectionTestUtils.getField(scheduler, "executing");

            var lowFuture = SchedulerTestServices.entry(lifecycle).submit(low);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(low) && executing.isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            SchedulerTestServices.entry(lifecycle).submit(high);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(high)
                                    && executing.isEmpty()
                                    && highAttempts.get() == 1;
                        } finally {
                            lock.unlock();
                        }
                    });

            var throttles =
                    (ScopeThrottleTable) ReflectionTestUtils.getField(scheduler, "throttles");
            long seqBefore;
            lock.lock();
            try {
                seqBefore = throttles.capacitySequence();
            } finally {
                lock.unlock();
            }

            lifecycle.cancel(low, CancelReason.CLIENT_CANCELLED);
            assertFalse(lowFuture.get(3, TimeUnit.SECONDS).isSuccess());

            long seqAfter;
            boolean highStillParked;
            lock.lock();
            try {
                seqAfter = throttles.capacitySequence();
                highStillParked = orderedQueue.isParked(high);
            } finally {
                lock.unlock();
            }

            assertEquals(
                    seqBefore,
                    seqAfter,
                    "Cancelling an unpinned lower-priority Decode waiter must not advance"
                            + " capacityChangeSequence or broadcast a spurious wakeup");
            assertTrue(highStillParked);
            assertEquals(
                    1,
                    highAttempts.get(),
                    "Higher-priority unpinned Decode waiter must not be spuriously re-selected"
                            + " when a lower-priority waiter is cancelled");
        } finally {
            closeAndShutdown(lifecycle, d1);
        }
    }

    @Test
    void unpinnedDepartureMustWakeLowerPriorityGroupWithoutSpuriouslyWakingHigherPriorityGroup()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new ControllablePreemption();
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                preemption,
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var pA = prefillEndpoint(config, notifier, "10.0.13.1:8001", "groupA");
        var dA1 = decodeEndpoint(config, notifier, "10.0.13.2:8002", "groupA");
        var dA2 = decodeEndpoint(config, notifier, "10.0.13.3:8002", "groupA");
        var dB = decodeEndpoint(config, notifier, "10.0.13.4:8002", "groupB");
        try {
            var highB = request(config, "p2-2-groupB-high", 95);
            var midUnpinned = request(config, "p2-2-unpinned-mid", 90);
            var lowA = request(config, "p2-2-groupA-low", 30);
            preemption.acceptStart = req -> req == midUnpinned;

            when(router.usesDispatcher(highB)).thenReturn(false);
            when(router.usesDispatcher(midUnpinned)).thenReturn(true);
            when(router.usesDispatcher(lowA)).thenReturn(true);
            when(router.resolvePolicyGroup(highB)).thenReturn("groupB");
            when(router.resolvePolicyGroup(midUnpinned)).thenReturn(null);
            when(router.resolvePolicyGroup(lowA)).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(dA1);

            var highBAttempts = new AtomicInteger();
            when(router.selectAndRegister(eq(highB), eq("groupB")))
                    .thenAnswer(
                            call -> {
                                highBAttempts.incrementAndGet();
                                return SelectionResult.blocked(
                                        new CapacityKey(RoleType.DECODE, "groupB", dB.ipPort()));
                            });
            when(router.choosePrefill(eq(midUnpinned), isNull()))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(pA, "groupA", 100L, System.nanoTime())));
            when(router.choosePrefill(eq(lowA), eq("groupA")))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(pA, "groupA", 100L, System.nanoTime())));
            when(router.selectAndRegister(
                            eq(midUnpinned),
                            isNull(),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(RoleType.DECODE, "groupA", dA1.ipPort())));
            when(router.selectAndRegister(eq(midUnpinned), isNull(), any(RoleSelection.class)))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            commitableRoute(midUnpinned, pA, dA1, "groupA")));
            when(router.selectAndRegister(
                            eq(lowA), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            commitableRoute(lowA, pA, dA2, "groupA")));

            var midInPreemption = new CountDownLatch(1);
            preemption.onStart =
                    (selection, handler) -> {
                        preemption.installWork(
                                selection,
                                () ->
                                        handler.accept(
                                                RoleSelection.decode(
                                                        dA1,
                                                        dA1.selectionSnapshot().topology(),
                                                        new DecodeEndpoint.RequestRegistration(
                                                                dA1.getStatus().getGenerationId(),
                                                                midUnpinned.getRequestId()))));
                        midInPreemption.countDown();
                    };

            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            var executing = (Map<?, ?>) ReflectionTestUtils.getField(scheduler, "executing");

            SchedulerTestServices.entry(lifecycle).submit(highB);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(highB)
                                    && executing.isEmpty()
                                    && highBAttempts.get() == 1;
                        } finally {
                            lock.unlock();
                        }
                    });

            var midFuture = SchedulerTestServices.entry(lifecycle).submit(midUnpinned);
            assertTrue(midInPreemption.await(2, TimeUnit.SECONDS));

            var lowFuture = SchedulerTestServices.entry(lifecycle).submit(lowA);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(lowA) && executing.isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            preemption.triggerReady();

            assertTrue(midFuture.get(3, TimeUnit.SECONDS).isSuccess());
            assertTrue(
                    lowFuture.get(3, TimeUnit.SECONDS).isSuccess(),
                    "Lower-priority groupA waiter must wake immediately when unpinned priority 90"
                            + " departs");
            assertEquals(
                    1,
                    highBAttempts.get(),
                    "Higher-priority groupB waiter (95) must not be spuriously woken when unpinned"
                            + " priority 90 departs");
        } finally {
            closeAndShutdown(lifecycle, pA, dA1, dA2, dB);
        }
    }

    @Test
    void
            unpinnedDepartureMustStillWakeUnpinnedOrderedWaiterWhenConcreteGroupDispatcherConsumesPermit()
                    throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new ControllablePreemption();
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                preemption,
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var pA = prefillEndpoint(config, notifier, "10.0.14.1:8001", "groupA");
        var dA = decodeEndpoint(config, notifier, "10.0.14.2:8002", "groupA");
        var pB = prefillEndpoint(config, notifier, "10.0.14.3:8001", "groupB");
        var dB = decodeEndpoint(config, notifier, "10.0.14.4:8002", "groupB");
        try {
            var groupADispatcherWaiter = request(config, "p2-2-groupA-dispatcher-60", 60);
            var unpinnedHigh = request(config, "p2-2-unpinned-high-90", 90);
            var unpinnedLow = request(config, "p2-2-unpinned-low-50", 50);
            preemption.acceptStart = req -> req == unpinnedHigh;

            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.resolvePolicyGroup(groupADispatcherWaiter)).thenReturn("groupA");
            when(router.resolvePolicyGroup(unpinnedHigh)).thenReturn(null);
            when(router.resolvePolicyGroup(unpinnedLow)).thenReturn(null);
            when(router.blockedEndpoint(any())).thenReturn(dA);

            when(router.choosePrefill(eq(groupADispatcherWaiter), eq("groupA")))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(pA, "groupA", 100L, System.nanoTime())));
            when(router.choosePrefill(eq(unpinnedHigh), isNull()))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(pA, "groupA", 100L, System.nanoTime())));
            when(router.choosePrefill(eq(unpinnedLow), isNull()))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            assignment(pB, "groupB", 100L, System.nanoTime())));

            when(router.selectAndRegister(
                            eq(groupADispatcherWaiter),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(RoleType.DECODE, "groupA", dA.ipPort())));
            when(router.selectAndRegister(
                            eq(unpinnedHigh),
                            isNull(),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(RoleType.DECODE, "groupA", dA.ipPort())));
            when(router.selectAndRegister(eq(unpinnedHigh), isNull(), any(RoleSelection.class)))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            commitableRoute(unpinnedHigh, pA, dA, "groupA")));
            when(router.selectAndRegister(
                            eq(unpinnedLow),
                            isNull(),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            call ->
                                    SelectionResult.success(
                                            commitableRoute(unpinnedLow, pB, dB, "groupB")));

            var highInPreemption = new CountDownLatch(1);
            preemption.onStart =
                    (selection, handler) -> {
                        preemption.installWork(
                                selection,
                                () ->
                                        handler.accept(
                                                RoleSelection.decode(
                                                        dA,
                                                        dA.selectionSnapshot().topology(),
                                                        new DecodeEndpoint.RequestRegistration(
                                                                dA.getStatus().getGenerationId(),
                                                                unpinnedHigh.getRequestId()))));
                        highInPreemption.countDown();
                    };

            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(scheduler, "dispatcher");
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            var executing = (Map<?, ?>) ReflectionTestUtils.getField(scheduler, "executing");

            SchedulerTestServices.entry(lifecycle).submit(groupADispatcherWaiter);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(groupADispatcherWaiter)
                                    && !dispatcher.contains(groupADispatcherWaiter)
                                    && executing.isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            var highFuture = SchedulerTestServices.entry(lifecycle).submit(unpinnedHigh);
            assertTrue(highInPreemption.await(2, TimeUnit.SECONDS));

            var lowFuture = SchedulerTestServices.entry(lifecycle).submit(unpinnedLow);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(unpinnedLow) && executing.isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            preemption.triggerReady();

            assertTrue(highFuture.get(3, TimeUnit.SECONDS).isSuccess());
            assertTrue(
                    lowFuture.get(3, TimeUnit.SECONDS).isSuccess(),
                    "Unpinned lower-priority waiter in orderedQueue must wake immediately even"
                            + " when a concrete group's RouteDispatcher waiter consumes its own"
                            + " wakeup permit");
        } finally {
            closeAndShutdown(lifecycle, pA, dA, pB, dB);
        }
    }

    @Test
    void addPlannedLoadConcurrentWithRegisterSelectionMustNeverDriftPlannedTokens()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        var prefill = prefillEndpoint(config, new CapacityNotifier(), "10.0.12.1:8001", "groupA");
        var pool = Executors.newFixedThreadPool(2);
        try {
            long genId = prefill.getStatus().getGenerationId();
            for (int round = 0; round < 200; round++) {
                String reqId = "p2-3-race-" + round;
                var barrier = new CyclicBarrier(2);
                var plannerFuture =
                        pool.submit(
                                () -> {
                                    barrier.await(2, TimeUnit.SECONDS);
                                    var first = prefill.addPlannedLoad(reqId, 600L);
                                    var second = prefill.addPlannedLoad(reqId, 900L);
                                    prefill.releasePlannedLoad(first);
                                    prefill.releasePlannedLoad(second);
                                    return null;
                                });
                var registerFuture =
                        pool.submit(
                                () -> {
                                    barrier.await(2, TimeUnit.SECONDS);
                                    var reg =
                                            prefill.tryRegisterAssignedSelection(
                                                    reqId, genId, 900L, -1L);
                                    if (reg.status()
                                            == WorkerEndpoint.RegistrationStatus.REGISTERED) {
                                        prefill.releaseRequest(reg.value());
                                    }
                                    return null;
                                });
                plannerFuture.get(3, TimeUnit.SECONDS);
                registerFuture.get(3, TimeUnit.SECONDS);
                assertEquals(
                        0L,
                        prefill.plannedComputeTokens(),
                        "Planned compute tokens must converge to 0 after round " + round);
            }
        } finally {
            pool.shutdownNow();
            EndpointTestSupport.closeAndWait(prefill);
        }
    }

    private static void closeAndShutdown(RequestLifecycle lifecycle, WorkerEndpoint... endpoints) {
        for (var endpoint : endpoints) EndpointTestSupport.closeAndWait(endpoint);
        SchedulerTestServices.forOwner(lifecycle).shutdown(ShutdownMode.IMMEDIATE, Duration.ZERO);
    }

    private static FlexlbConfig priorityQueueConfig(long capacityCheckIntervalMs) {
        var config = SchedulingTestConfig.newConfig();
        SchedulingTestConfig.usePriorityQueue(config);
        config.queueScheduler().setCapacityCheckIntervalMs(capacityCheckIntervalMs);
        return config;
    }

    private static RequestContext request(FlexlbConfig config, String id, int priority) {
        var ctx = new RequestContext(config);
        ctx.setRequest(
                Request.builder().requestId(id).seqLen(100L).blockSize(1L).maxNewTokens(0).build());
        ctx.setSchedulingMetadata(
                SchedulingMetadata.of(priority, null, System.currentTimeMillis() + 60_000L, 50));
        return ctx;
    }

    private static PrefillEndpoint prefillEndpoint(
            FlexlbConfig config, CapacityNotifier notifier, String address, String group) {
        var parts = address.split(":");
        int port = Integer.parseInt(parts[1]);
        var status = createDiscovered(RoleType.PREFILL, group, parts[0], port, port + 1, null);
        var endpoint =
                EndpointTestSupport.realPrefill(
                        status,
                        config,
                        null,
                        new RequestRepository(),
                        mock(DeliveryMetricsReporter.class));
        ReflectionTestUtils.setField(endpoint, "capacityNotifier", notifier);
        var alive = new WorkerStatusResponse();
        alive.setAlive(true);
        EndpointTestSupport.applyStatus(endpoint, alive).run();
        return endpoint;
    }

    private static DecodeEndpoint decodeEndpoint(
            FlexlbConfig config, CapacityNotifier notifier, String address, String group) {
        var parts = address.split(":");
        int port = Integer.parseInt(parts[1]);
        var status = createDiscovered(RoleType.DECODE, group, parts[0], port, port + 1, null);
        var endpoint = EndpointTestSupport.decode(status, config);
        ReflectionTestUtils.setField(endpoint, "capacityNotifier", notifier);
        var alive = new WorkerStatusResponse();
        alive.setAlive(true);
        alive.setTotalKvCacheTokens(100_000L);
        alive.setAvailableKvCacheTokens(100_000L);
        EndpointTestSupport.applyStatus(endpoint, alive).run();
        return endpoint;
    }

    private static DecodeEndpoint mockDecodeClosingBeforeRegistrationCheck(
            String address, String group) {
        var endpoint = mock(DecodeEndpoint.class);
        var parts = address.split(":");
        int port = Integer.parseInt(parts[1]);
        var status = createDiscovered(RoleType.DECODE, group, parts[0], port, port + 1, null);
        when(endpoint.getStatus()).thenReturn(status);
        when(endpoint.ipPort()).thenReturn(address);
        when(endpoint.acceptsNewRequests()).thenReturn(true);
        when(endpoint.confirmSelection(any(), any()))
                .thenReturn(WorkerEndpoint.CommitStatus.COMMITTED);
        when(endpoint.registrationState(any()))
                .thenReturn(DecodeResources.RegistrationState.NOT_REGISTERED);
        when(endpoint.rollbackSelection(any())).thenReturn(true);
        return endpoint;
    }

    private static DecodeEndpoint mockDecodeInvalidRegistration(
            String address, String group, boolean accepting) {
        var endpoint = mock(DecodeEndpoint.class);
        var parts = address.split(":");
        int port = Integer.parseInt(parts[1]);
        var status = createDiscovered(RoleType.DECODE, group, parts[0], port, port + 1, null);
        when(endpoint.getStatus()).thenReturn(status);
        when(endpoint.ipPort()).thenReturn(address);
        when(endpoint.acceptsNewRequests()).thenReturn(accepting);
        when(endpoint.confirmSelection(any(), any()))
                .thenReturn(WorkerEndpoint.CommitStatus.INVALID_REGISTRATION);
        when(endpoint.rollbackSelection(any())).thenReturn(true);
        return endpoint;
    }

    private static PrefillSelectionStrategy.Assignment assignment(
            PrefillEndpoint prefill, String group, long tokens, long nowNanos) {
        var snap = prefill.selectionSnapshot();
        var selection =
                new PrefillSelectionStrategy.Selection(
                        prefill.ipPort(),
                        snap.generationId(),
                        tokens,
                        0L,
                        0L,
                        0L,
                        null,
                        prefill,
                        null,
                        snap);
        return new PrefillSelectionStrategy.Assignment(
                RoleType.PREFILL, group, group, selection, nowNanos);
    }

    private static RequestRoute commitableRoute(
            RequestContext req, PrefillEndpoint prefill, DecodeEndpoint decode, String group) {
        var pReg =
                prefill.tryRegisterSelection(
                        req.getRequestId(), prefill.selectionSnapshot(), 100L, -1L);
        assertEquals(WorkerEndpoint.RegistrationStatus.REGISTERED, pReg.status());
        var pStatus = new ServerStatus();
        pStatus.setRequestId(req.getRequestId());
        pStatus.setRole(RoleType.PREFILL);
        pStatus.setGroup(group);
        pStatus.setSuccess(true);
        var dReg =
                !org.mockito.Mockito.mockingDetails(decode).isMock()
                        ? decode.tryRegisterSelection(
                                        req.getRequestId(),
                                        decode.selectionSnapshot(),
                                        0L,
                                        0L,
                                        req.getPriority())
                                .value()
                        : new DecodeEndpoint.RequestRegistration(
                                decode.getStatus().getGenerationId(), req.getRequestId());
        var dStatus = new ServerStatus();
        dStatus.setRequestId(req.getRequestId());
        dStatus.setRole(RoleType.DECODE);
        dStatus.setGroup(group);
        dStatus.setSuccess(true);
        return new RequestRoute(
                req.getRequestId(),
                req.getConfig().getRequestLifecycle(),
                List.of(
                        SelectionTestSupport.prefill(prefill, pStatus, 100L, pReg.value()),
                        SelectionTestSupport.decode(decode, dStatus, dReg)));
    }

    /**
     * Test preemption double that lets tests hold and release result delivery deterministically.
     */
    private static final class ControllablePreemption implements RequestPreemption {
        private final List<Work> works = new CopyOnWriteArrayList<>();
        private final List<RequestContext> cancelledRequests = new CopyOnWriteArrayList<>();
        private final AtomicLong version = new AtomicLong();

        private volatile Runnable wakeup = () -> {};

        private volatile boolean ready;

        private Predicate<RequestContext> acceptStart = req -> true;
        private BiConsumer<RequestContext.SelectionAttempt, Consumer<RoleSelection>> onStart;

        @Override
        public void setWakeup(Runnable wakeup) {
            this.wakeup = wakeup;
        }

        @Override
        public boolean start(
                RequestContext.SelectionAttempt selection,
                WorkerEndpoint target,
                Consumer<RoleSelection> resultHandler) {
            if (!acceptStart.test(selection.requestContext())) return false;
            if (onStart != null) onStart.accept(selection, resultHandler);
            return true;
        }

        @Override
        public List<Work> pendingWork() {
            return List.copyOf(works);
        }

        @Override
        public void onCapacityChanged(WorkerEndpoint endpoint) {}

        @Override
        public long snapshotVersion() {
            return version.get();
        }

        @Override
        public void cancel(RequestContext request) {
            cancelledRequests.add(request);
            works.removeIf(work -> work.selection().requestContext() == request);
            version.incrementAndGet();
            wakeup.run();
        }

        @Override
        public void stopAdmission() {
            works.clear();
        }

        @Override
        public boolean isIdle() {
            return works.isEmpty();
        }

        @Override
        public void close() {
            works.clear();
        }

        int cancelledCount(RequestContext request) {
            int count = 0;
            for (var cancelled : cancelledRequests) {
                if (cancelled == request) count++;
            }
            return count;
        }

        void installWork(RequestContext.SelectionAttempt selection, Runnable action) {
            Work[] holder = new Work[1];
            holder[0] =
                    new Work(
                            selection,
                            () -> {
                                if (!ready) return;
                                try {
                                    action.run();
                                } finally {
                                    works.remove(holder[0]);
                                    version.incrementAndGet();
                                    wakeup.run();
                                }
                            },
                            () -> ready);
            works.add(holder[0]);
            version.incrementAndGet();
            wakeup.run();
        }

        void triggerReady() {
            ready = true;
            version.incrementAndGet();
            wakeup.run();
        }
    }
}
