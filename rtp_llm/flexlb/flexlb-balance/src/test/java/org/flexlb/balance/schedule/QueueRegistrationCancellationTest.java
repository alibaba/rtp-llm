package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.queue.ListSchedulingQueue;
import org.flexlb.balance.queue.OrderedRequestQueue;
import org.flexlb.balance.queue.SchedulingQueue;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.CapacityKey;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.CapacityNotifierTestSupport;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.nullable;
import static org.mockito.ArgumentMatchers.same;
import static org.mockito.Mockito.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.nullable;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Real registration and queue lifecycle; endpoint selection is isolated by a mock router.
 */
class QueueRegistrationCancellationTest {
    @Test
    void factoryWaitsForExplicitStartBeforeSelectingQueuedRequests() throws Exception {
        try (Fixture f = new Fixture(false)) {
            var selected = new CountDownLatch(1);
            when(f.router.selectAndRegister(any(), nullable(String.class)))
                    .thenAnswer(
                            call -> {
                                selected.countDown();
                                return SelectionResult.blocked(
                                        new CapacityKey(
                                                org.flexlb.config.service.RoleType.PREFILL,
                                                null,
                                                null));
                            });
            var request = f.context(907L);
            var future = SchedulerTestServices.entry(f.queue).submit(request);
            assertFalse(selected.await(100, TimeUnit.MILLISECONDS));
            assertFalse(future.isDone());
            f.queue.start();
            assertTrue(selected.await(2, TimeUnit.SECONDS));
            SchedulerTestServices.lifecycle(f.queue).cancel(request, CancelReason.CLIENT_CANCELLED);
            assertFalse(future.get(2, TimeUnit.SECONDS).isSuccess());
        }
    }

    @Test
    void alternateQueueUsesTheDefaultSchedulerCancellationAndShutdown() throws Exception {
        try (Fixture f = new Fixture(true, new ListSchedulingQueue())) {
            when(f.router.selectAndRegister(any(), nullable(String.class)))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(
                                            org.flexlb.config.service.RoleType.PREFILL,
                                            null,
                                            null)));
            var context = f.context(909L);
            var future = SchedulerTestServices.entry(f.queue).submit(context);
            RequestProtocolTestSupport.awaitGlobalCapacityWaiters(f.queue, 1);
            SchedulerTestServices.lifecycle(f.queue).cancel(context, CancelReason.CLIENT_CANCELLED);
            assertFalse(future.get(2, TimeUnit.SECONDS).isSuccess());
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.runtime.requests().liveRequestCount() == 0);
        }
    }

    @ParameterizedTest(name = "capacity-blocked FIFO request, alternativeQueue={0}")
    @ValueSource(booleans = {false, true})
    void capacityBlockedRequestWaitsForNotificationBeforeRetry(boolean alternativeQueue)
            throws Exception {
        var config = SchedulingTestConfig.newConfig();
        var fifo = SchedulingTestConfig.useFifoQueue(config);
        fifo.getPrefillDispatch().setDecisionBatchSize(1);
        fifo.setCapacityCheckIntervalMs(60_000L);
        SchedulingQueue queue =
                alternativeQueue ? new ListSchedulingQueue() : new OrderedRequestQueue(false);
        try (var f = new Fixture(false, queue, config)) {
            var waiter = f.context(910L);
            var next = f.context(911L);
            var blocker = new CapacityKey(RoleType.PREFILL, null, null);
            var terminal =
                    SelectionResult.<RequestRoute, CapacityKey>rejected(
                            Response.error(StrategyErrorType.NO_PREFILL_WORKER));
            when(f.router.selectAndRegister(same(waiter), nullable(String.class)))
                    .thenReturn(SelectionResult.blocked(blocker))
                    .thenReturn(terminal);
            when(f.router.selectAndRegister(same(next), nullable(String.class)))
                    .thenReturn(terminal);

            // Both requests are queued before start. Finishing the second FIFO request proves
            // the scheduler has made another decision since the first request was blocked.
            var entry = SchedulerTestServices.entry(f.queue);
            var waiterResponse = entry.submit(waiter);
            var nextResponse = entry.submit(next);
            f.queue.start();
            assertEquals(
                    StrategyErrorType.NO_PREFILL_WORKER.getErrorCode(),
                    nextResponse.get(2, TimeUnit.SECONDS).getCode());
            verify(f.router).selectAndRegister(same(waiter), nullable(String.class));
            assertFalse(waiterResponse.isDone(), "blocked request must wait for Prefill capacity");

            CapacityNotifierTestSupport.notifyChanged(f.notifier, blocker);
            assertEquals(
                    StrategyErrorType.NO_PREFILL_WORKER.getErrorCode(),
                    waiterResponse.get(2, TimeUnit.SECONDS).getCode());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void cancellationSettlesBeforeQueueStartsAndSurvivesShutdown(boolean futureCancellation)
            throws Exception {
        try (Fixture f = new Fixture(false)) {
            var context = f.context(908L);
            var future = SchedulerTestServices.entry(f.queue).submit(context);
            try {
                if (futureCancellation) {
                    assertTrue(future.cancel(false));
                    assertTrue(future.isCancelled());
                } else {
                    SchedulerTestServices.lifecycle(f.queue)
                            .cancel(context, CancelReason.CLIENT_CANCELLED);
                    assertEquals(
                            StrategyErrorType.REQUEST_CANCELLED.getErrorCode(),
                            future.get(2, TimeUnit.SECONDS).getCode());
                }
                RequestProtocolTestSupport.awaitCondition(
                        () -> f.runtime.requests().liveRequestCount() == 0);
            } finally {
                SchedulerTestSupport.startScheduling(f.queue);
            }
            f.queue.close();
            assertEquals(
                    RequestState.State.CANCELLED,
                    f.runtime.requests().getRequestState("908").state());
            verify(f.router, never()).selectAndRegister(any(), nullable(String.class));
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void completionBeforeSubmitEventCannotRestoreTheRequest(boolean cancel) throws Exception {
        try (Fixture f = new Fixture();
                var executor = Executors.newSingleThreadExecutor()) {
            var enteringQueue = new CountDownLatch(1);
            var continueSubmit = new CountDownLatch(1);
            when(f.router.resolvePolicyGroup(any()))
                    .thenAnswer(
                            call -> {
                                enteringQueue.countDown();
                                RequestProtocolTestSupport.await(continueSubmit);
                                return "g";
                            });
            RequestContext context = f.context(906L);
            var submit =
                    executor.submit(() -> SchedulerTestServices.entry(f.queue).submit(context));
            try {
                assertTrue(enteringQueue.await(2, TimeUnit.SECONDS));
                var future = context.getFuture();
                assertTrue(
                        cancel
                                ? future.cancel(false)
                                : future.completeExceptionally(
                                        new IllegalStateException("client failed")));
            } finally {
                continueSubmit.countDown();
            }
            assertTrue(submit.get(2, TimeUnit.SECONDS).isDone());
            f.queue.close();
            assertEquals(0, RequestProtocolTestSupport.queuedCount(f.queue));
            verify(f.router, never()).selectAndRegister(any(), nullable(String.class));
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void externalCompletionRemovesParkedEntryWithoutWaitingForCapacity(boolean cancel)
            throws Exception {
        try (Fixture f = new Fixture()) {
            when(f.router.selectAndRegister(any(), nullable(String.class)))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(
                                            org.flexlb.config.service.RoleType.DECODE, "g", null)));
            var future = SchedulerTestServices.entry(f.queue).submit(f.context(907L));
            RequestProtocolTestSupport.awaitGlobalCapacityWaiters(f.queue, 1);
            assertTrue(
                    cancel
                            ? future.cancel(false)
                            : future.completeExceptionally(
                                    new IllegalStateException("client failed")));
            RequestProtocolTestSupport.awaitCondition(
                    () -> RequestProtocolTestSupport.queuedCount(f.queue) == 0);
        }
    }

    @Test
    void registrationHookRunsBeforeSelectionAndNormalRequestsStillStart() throws Exception {
        try (Fixture f = new Fixture()) {
            AtomicBoolean listening = new AtomicBoolean();
            when(f.router.selectAndRegister(any(), nullable(String.class)))
                    .thenAnswer(
                            call -> {
                                assertTrue(
                                        listening.get(),
                                        "selection cannot precede listener installation");
                                return SelectionResult.rejected(
                                        Response.error(StrategyErrorType.RESOURCE_EXHAUSTED));
                            });
            RequestContext context = f.context(901L);
            var result =
                    SchedulerTestServices.entry(f.queue)
                            .submit(
                                    context,
                                    () -> {
                                        assertSame(
                                                SchedulerTestServices.lifecycle(f.queue),
                                                SchedulerTestSupport.repository(f.queue)
                                                        .ownerOf(context));
                                        assertNotNull(context.getFuture());
                                        assertEquals(
                                                0, RequestProtocolTestSupport.queuedCount(f.queue));
                                        verify(f.router, never())
                                                .selectAndRegister(any(), nullable(String.class));
                                        listening.set(true);
                                    });
            assertFalse(result.get(2L, TimeUnit.SECONDS).isSuccess());
            verify(f.router).selectAndRegister(any(), nullable(String.class));
        }
    }

    @Test
    void cancellationDuringRegistrationHookPreventsEnqueueAndSelection() throws Exception {
        try (Fixture f = new Fixture()) {
            RequestContext context = f.context(902L);
            var result =
                    SchedulerTestServices.entry(f.queue)
                            .submit(
                                    context,
                                    () -> {
                                        assertSame(
                                                SchedulerTestServices.lifecycle(f.queue),
                                                SchedulerTestSupport.repository(f.queue)
                                                        .ownerOf(context));
                                        assertNotNull(
                                                SchedulerTestServices.lifecycle(f.queue)
                                                        .cancel(
                                                                "902",
                                                                CancelReason.CLIENT_CANCELLED));
                                    });
            assertFalse(result.get(2L, TimeUnit.SECONDS).isSuccess());
            assertEquals(0, RequestProtocolTestSupport.queuedCount(f.queue));
            verify(f.router, never()).selectAndRegister(any(), nullable(String.class));
        }
    }

    @Test
    void concurrentCancellationBeforeHookReturnsPreventsSelection() throws Exception {
        try (Fixture f = new Fixture();
                var executor = Executors.newSingleThreadExecutor()) {
            var registered = new CountDownLatch(1);
            var resume = new CountDownLatch(1);
            var submitted =
                    executor.submit(
                            () ->
                                    SchedulerTestServices.entry(f.queue)
                                            .submit(
                                                    f.context(903L),
                                                    () -> {
                                                        registered.countDown();
                                                        try {
                                                            assertTrue(
                                                                    resume.await(
                                                                            2L, TimeUnit.SECONDS));
                                                        } catch (InterruptedException error) {
                                                            Thread.currentThread().interrupt();
                                                            throw new IllegalStateException(error);
                                                        }
                                                    }));
            try {
                assertTrue(registered.await(2L, TimeUnit.SECONDS));
                assertNotNull(
                        SchedulerTestServices.lifecycle(f.queue)
                                .cancel("903", CancelReason.CLIENT_CANCELLED));
                SchedulerTestSupport.shutdown(SchedulerTestSupport.runtime(f.queue));

                assertFalse(submitted.isDone(), "a cancelled hook holds no scheduling resources");
            } finally {
                resume.countDown();
            }
            assertFalse(submitted.get(2L, TimeUnit.SECONDS).get(2L, TimeUnit.SECONDS).isSuccess());
            verify(f.router, never()).selectAndRegister(any(), nullable(String.class));
            SchedulerTestSupport.shutdown(SchedulerTestSupport.runtime(f.queue));
        }
    }

    @Test
    void failedHookTerminatesRequestAndRejectedSubmissionsDoNotInvokeHook() throws Exception {
        try (Fixture f = new Fixture()) {
            var result =
                    SchedulerTestServices.entry(f.queue)
                            .submit(
                                    f.context(904L),
                                    () -> {
                                        throw new IllegalStateException(
                                                "listener installation failed");
                                    });
            assertFalse(result.get(2L, TimeUnit.SECONDS).isSuccess());
            verify(f.router, never()).selectAndRegister(any(), nullable(String.class));
            SchedulerTestSupport.runtime(f.queue).requests().stopAccepting();
            AtomicBoolean called = new AtomicBoolean();
            assertFalse(
                    SchedulerTestServices.entry(f.queue)
                            .submit(f.context(905L), () -> called.set(true))
                            .get()
                            .isSuccess());
            assertFalse(called.get());
        }
    }

    /**
     * Wires a real queued scheduler with a controllable start and pluggable placement queue while isolating worker selection.
     */
    private static final class Fixture implements AutoCloseable {
        final FlexlbConfig config;
        final CapacityNotifier notifier = new CapacityNotifier();
        final RequestRouteSelector router = mock(RequestRouteSelector.class);
        final SchedulerTestServices runtime;
        final QueuedRequestScheduler queue;

        Fixture() {
            this(true);
        }

        Fixture(boolean start) {
            this(start, new OrderedRequestQueue(false));
        }

        Fixture(boolean start, SchedulingQueue schedulingQueue) {
            this(start, schedulingQueue, SchedulingTestConfig.newConfig());
        }

        Fixture(boolean start, SchedulingQueue schedulingQueue, FlexlbConfig config) {
            this.config = config;
            SchedulingTestConfig.useFifoQueue(config);
            var service = mock(ConfigService.class);
            when(service.loadBalanceConfig()).thenReturn(config);
            var batches = mock(DeliveryMetricsReporter.class);
            runtime =
                    new SchedulerTestServices(
                            new RequestRepository(),
                            mock(EndpointRegistry.class),
                            batches,
                            mock(RequestSchedulerReporter.class),
                            SchedulerTestSupport.dispatcher(),
                            service,
                            mock(EngineGrpcClient.class));
            queue =
                    (QueuedRequestScheduler)
                            SchedulerTestServices.create(
                                    runtime.newLifecycle(
                                            config,
                                            SchedulingTestConfig.capacity(config),
                                            mock(
                                                    org.flexlb.balance.requestlog
                                                            .TheoryCacheHitReporter.class)),
                                    config,
                                    router,
                                    org.flexlb.balance.schedule.RequestPreemptionTestSupport.mock(),
                                    notifier,
                                    schedulingQueue);
            runtime.registerScheduler(queue);
            if (start) {
                SchedulerTestSupport.startScheduling(queue);
            }
        }

        @Override
        public void close() {
            SchedulerTestSupport.shutdown(runtime);
        }

        RequestContext context(long id) {
            return RequestProtocolTestSupport.context(config, id);
        }
    }
}
