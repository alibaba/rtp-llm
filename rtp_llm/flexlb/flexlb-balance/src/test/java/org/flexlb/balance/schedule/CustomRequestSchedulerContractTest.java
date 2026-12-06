package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.queue.ListSchedulingQueue;
import org.flexlb.balance.queue.OrderedRequestQueue;
import org.flexlb.balance.queue.SchedulingQueue;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.concurrent.TimeUnit;

import static org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.any;
import static org.mockito.Mockito.isNull;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

/**
 * A custom scheduler owns its decisions and triggers while inheriting shared request management.
 */
class CustomRequestSchedulerContractTest {
    @Test
    void missingSchedulingMetadataIsRejectedWithoutCreatingDefaults() {
        try (var scheduler = new ManualScheduler(true)) {
            var context = RequestProtocolTestSupport.context(scheduler.config, 81904L);
            context.setSchedulingMetadata(null);
            assertEquals(
                    StrategyErrorType.INVALID_REQUEST.getErrorCode(),
                    scheduler.submit(context).join().getCode());
            org.junit.jupiter.api.Assertions.assertNull(context.getSchedulingMetadata());
            org.junit.jupiter.api.Assertions.assertFalse(context.isRegistered());
            assertEquals(0, scheduler.runtime.requests().liveRequestCount());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void schedulerChoosesTimeoutErrorForEveryTimeoutEntry(boolean queued) throws Exception {
        try (var scheduler =
                new ManualScheduler(true, queued) {
                    @Override
                    public StrategyErrorType schedulingTimeoutError() {
                        return StrategyErrorType.ADMISSION_UNAVAILABLE;
                    }
                }) {
            var expired = RequestProtocolTestSupport.context(scheduler.config, 81901L);
            expired.setSchedulingMetadata(
                    org.flexlb.balance.schedule.SchedulingMetadata.of(
                            50, null, System.currentTimeMillis() - 1, 50));
            assertEquals(
                    StrategyErrorType.ADMISSION_UNAVAILABLE.getErrorCode(),
                    scheduler.submit(expired).get(2, TimeUnit.SECONDS).getCode());

            var timed = RequestProtocolTestSupport.context(scheduler.config, 81902L);
            var timedResult = scheduler.submit(timed);
            var deadline = timed.deadlines().request();
            scheduler.onDeadline(deadline, deadline.atMs());
            assertEquals(
                    StrategyErrorType.ADMISSION_UNAVAILABLE.getErrorCode(),
                    timedResult.get(2, TimeUnit.SECONDS).getCode());

            var cancelled = RequestProtocolTestSupport.context(scheduler.config, 81903L);
            var cancelledResult = scheduler.submit(cancelled);
            scheduler.cancel("81903", CancelReason.DEADLINE_EXCEEDED);
            assertEquals(
                    StrategyErrorType.ADMISSION_UNAVAILABLE.getErrorCode(),
                    cancelledResult.get(2, TimeUnit.SECONDS).getCode());
        }
    }

    @Test
    void customBeanReplacesDefaultAssemblyWithoutCreatingItsDependencies() {
        try (ManualScheduler scheduler = new ManualScheduler(true)) {
            var config = mock(ConfigService.class);
            when(config.loadBalanceConfig()).thenReturn(scheduler.config);
            new org.springframework.boot.test.context.runner.ApplicationContextRunner()
                    .withUserConfiguration(SchedulerConfiguration.class)
                    .withBean(
                            "environmentConfigSource",
                            org.flexlb.config.loading.source.ConfigSource.class,
                            () -> mock(org.flexlb.config.loading.source.ConfigSource.class))
                    .withBean(
                            "nacosConfigSource",
                            org.flexlb.config.loading.source.ConfigSource.class,
                            () -> mock(org.flexlb.config.loading.source.ConfigSource.class))
                    .withBean(
                            "uniConfigConfigSource",
                            org.flexlb.config.loading.source.ConfigSource.class,
                            () -> mock(org.flexlb.config.loading.source.ConfigSource.class))
                    .withBean(ConfigService.class, () -> config)
                    .withBean(RequestScheduler.class, () -> scheduler)
                    .run(
                            context -> {
                                org.assertj.core.api.Assertions.assertThat(context)
                                        .hasSingleBean(RequestScheduler.class)
                                        .doesNotHaveBean(QueuedRequestScheduler.class)
                                        .doesNotHaveBean(EndpointRegistry.class);
                                org.junit.jupiter.api.Assertions.assertSame(
                                        scheduler, context.getBean(RequestScheduler.class));
                            });
        }
    }

    @Test
    void customSchedulerBeanIsWiredIntoRoutingServiceWithoutLifecycleBackReference() {
        var config = SchedulingTestConfig.newConfig();
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var customScheduler = mock(RequestScheduler.class);
        new org.springframework.boot.test.context.runner.ApplicationContextRunner()
                .withUserConfiguration(SchedulerConfiguration.class, RequestRoutingService.class)
                .withBean(
                        "environmentConfigSource",
                        org.flexlb.config.loading.source.ConfigSource.class,
                        () -> mock(org.flexlb.config.loading.source.ConfigSource.class))
                .withBean(
                        "nacosConfigSource",
                        org.flexlb.config.loading.source.ConfigSource.class,
                        () -> mock(org.flexlb.config.loading.source.ConfigSource.class))
                .withBean(
                        "uniConfigConfigSource",
                        org.flexlb.config.loading.source.ConfigSource.class,
                        () -> mock(org.flexlb.config.loading.source.ConfigSource.class))
                .withBean(ConfigService.class, () -> configService)
                .withBean(RequestRepository.class, RequestRepository::new)
                .withBean(
                        EngineRequestCanceller.class,
                        () -> new EngineRequestCanceller(mock(EngineGrpcClient.class)))
                .withBean(TheoryCacheHitReporter.class, () -> mock(TheoryCacheHitReporter.class))
                .withBean(RequestRouteSelector.class, () -> mock(RequestRouteSelector.class))
                .withBean(
                        org.flexlb.cache.match.CacheAwareService.class,
                        () -> mock(org.flexlb.cache.match.CacheAwareService.class))
                .withBean(RequestScheduler.class, () -> customScheduler)
                .run(
                        context -> {
                            var routingService = context.getBean(RequestRoutingService.class);
                            var lifecycle = context.getBean(RequestLifecycle.class);
                            org.junit.jupiter.api.Assertions.assertSame(
                                    customScheduler,
                                    org.springframework.test.util.ReflectionTestUtils.getField(
                                            routingService, "scheduler"));
                            org.junit.jupiter.api.Assertions.assertNull(
                                    SchedulerTestServices.scheduler(lifecycle));
                        });
    }

    @Test
    void cancellationFencesAnAdmissionAlreadyStartedByACustomScheduler() throws Exception {
        try (ManualScheduler scheduler = new ManualScheduler(true)) {
            var context = RequestProtocolTestSupport.context(scheduler.config, 81004L);
            var result = scheduler.submit(context);
            var admission = SchedulerTestSupport.claim(scheduler, "81004", result);
            assertNotNull(admission);
            try {
                scheduler.cancel("81004", CancelReason.CLIENT_CANCELLED);
                assertFalse(
                        org.flexlb.balance.schedule.SchedulerTestSupport.isAdmissionOpen(
                                scheduler, context));
                scheduler.advance();
                org.mockito.Mockito.verifyNoInteractions(scheduler.selector);
            } finally {
                SchedulerTestSupport.lifecycle(scheduler).endSelection(admission);
            }
            assertFalse(result.get(2, TimeUnit.SECONDS).isSuccess());
            RequestProtocolTestSupport.awaitCondition(
                    () -> scheduler.runtime.requests().liveRequestCount() == 0);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void queuePreservesScanBudgetRetryAndExactRestore(boolean alternative) {
        SchedulingQueue queue =
                alternative ? new ListSchedulingQueue() : new OrderedRequestQueue(false);
        var config = SchedulingTestConfig.newConfig();
        var first = RequestProtocolTestSupport.context(config, 81005L);
        var second = RequestProtocolTestSupport.context(config, 81006L);
        queue.add(first);
        queue.add(second);
        assertTrue(queue.scanForPlanningCandidates(2, 1, entry -> false).isEmpty());
        assertEquals(
                java.util.List.of(second), queue.scanForPlanningCandidates(2, 1, entry -> true));
        queue.beginScan();
        assertEquals(
                java.util.List.of(first), queue.scanForPlanningCandidates(2, 1, entry -> true));
        long sequence = first.getPlacementSequence();
        assertTrue(queue.remove(first));
        assertFalse(queue.remove(first));
        queue.restore(first);
        assertEquals(sequence, first.getPlacementSequence());
        assertEquals(2, queue.drain().size());
        assertEquals(0, queue.size());
        assertFalse(queue.hasUnscannedRequests());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void callerControlsProgressButCancellationUsesSharedLifecycle(boolean alternative)
            throws Exception {
        try (ManualScheduler scheduler = new ManualScheduler(alternative)) {
            var context = RequestProtocolTestSupport.context(scheduler.config, 81001L);
            var result = scheduler.submit(context);
            assertFalse(result.isDone());
            scheduler.cancel("81001", CancelReason.CLIENT_CANCELLED);
            assertEquals(
                    StrategyErrorType.REQUEST_CANCELLED.getErrorCode(),
                    result.get(2, TimeUnit.SECONDS).getCode());
            assertEquals(0, scheduler.queue.size());
            assertFalse(scheduler.advance());
            verifyNoInteractions(scheduler.selector);
            RequestProtocolTestSupport.awaitCondition(
                    () -> scheduler.runtime.requests().liveRequestCount() == 0);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void deadlineUsesSameInvalidationWithoutWaitingForSchedulingTurn(boolean alternative)
            throws Exception {
        try (ManualScheduler scheduler = new ManualScheduler(alternative)) {
            var context = RequestProtocolTestSupport.context(scheduler.config, 81002L);
            var result = scheduler.submit(context);
            var deadline = context.deadlines().request();
            scheduler.onDeadline(deadline, deadline.atMs());
            assertFalse(result.get(2, TimeUnit.SECONDS).isSuccess());
            RequestProtocolTestSupport.awaitCondition(() -> scheduler.queue.size() == 0);
            assertEquals(CancelReason.DEADLINE_EXCEEDED, context.cancellationReason());
            assertFalse(scheduler.advance());
            verifyNoInteractions(scheduler.selector);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void customSchedulingTurnCanCompleteARegisteredRequest(boolean alternative) throws Exception {
        try (ManualScheduler scheduler = new ManualScheduler(alternative)) {
            var context = RequestProtocolTestSupport.context(scheduler.config, 81003L);
            var result = scheduler.submit(context);
            assertFalse(result.isDone());
            assertTrue(scheduler.advance());
            assertEquals(
                    StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(),
                    result.get(2, TimeUnit.SECONDS).getCode());
            verify(scheduler.selector).selectAndRegister(context, null);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void customSchedulerOwnsDeadlineForBothRequestModes(boolean queued) throws Exception {
        var due = new java.util.concurrent.atomic.AtomicLong(Long.MAX_VALUE);
        var dispatched = new java.util.concurrent.atomic.AtomicLong();
        var scheduled = new java.util.concurrent.CountDownLatch(1);
        try (var scheduler =
                new ManualScheduler(true, queued) {
                    @Override
                    public void scheduleRequest(RequestContext request) {
                        super.scheduleRequest(request);
                        due.set(System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(80));
                        runtime.taskTimer().schedule(this::schedule, 80L);
                    }

                    public void schedule() {
                        long now = System.nanoTime();
                        if (now < due.get()) throw new AssertionError("timer ran before deadline");
                        if (advance()) dispatched.set(now);
                        scheduled.countDown();
                    }
                }) {
            scheduler.start();
            var future =
                    scheduler.submit(RequestProtocolTestSupport.context(scheduler.config, 81006L));
            assertFalse(future.isDone(), "admission must not bypass the scheduler's deadline");
            assertFalse(future.get(2, TimeUnit.SECONDS).isSuccess());
            assertTrue(scheduled.await(2, TimeUnit.SECONDS));
            assertTrue(dispatched.get() >= due.get());
            verify(scheduler.selector).selectAndRegister(any(), isNull());
        }
    }

    @Test
    void customSchedulerOwnsEndpointSubscriptions() throws Exception {
        var availability = new CapacityNotifier();
        var changed = new java.util.concurrent.atomic.AtomicBoolean();
        var scheduled = new java.util.concurrent.CountDownLatch(1);
        try (var scheduler =
                new ManualScheduler(true) {
                    private final CapacityNotifier.Listener listener =
                            key -> {
                                changed.set(true);
                                schedule();
                            };

                    @Override
                    public void start() {
                        availability.addListener(listener);
                    }

                    @Override
                    public void stop() {
                        availability.removeListener(listener);
                    }

                    public void schedule() {
                        if (changed.get()) scheduled.countDown();
                    }
                }) {
            scheduler.start();
            var endpoint = mock(PrefillEndpoint.class);
            when(endpoint.getStatus())
                    .thenReturn(
                            createDiscovered(
                                    org.flexlb.config.service.RoleType.PREFILL,
                                    null,
                                    "127.0.0.1",
                                    8100,
                                    8101,
                                    null));
            when(endpoint.ipPort()).thenReturn("127.0.0.1:8100");
            availability.notifyChanged(endpoint);
            assertTrue(scheduled.await(2, TimeUnit.SECONDS));
        }
    }

    @Test
    void schedulingShutdownChecksCustomSchedulerShutdownThread() {
        var failure = new IllegalStateException("custom scheduler shutdown thread");
        var reject = new java.util.concurrent.atomic.AtomicBoolean(true);
        try (var scheduler =
                new ManualScheduler(true) {
                    @Override
                    public void checkShutdownThread() {
                        if (reject.get()) throw failure;
                    }
                }) {
            scheduler.lifecycle.checkShutdownThread();
            var thrown =
                    org.junit.jupiter.api.Assertions.assertThrows(
                            IllegalStateException.class,
                            () -> SchedulerTestSupport.shutdown(scheduler.runtime));
            org.junit.jupiter.api.Assertions.assertSame(failure, thrown);
            reject.set(false);
        }
    }

    /**
     * Exposes manual scheduling turns while retaining the shared request lifecycle and shutdown facilities.
     */
    private static class ManualScheduler implements RequestScheduler {
        final FlexlbConfig config;
        final SchedulerTestServices runtime;
        final RequestLifecycle lifecycle;
        final SchedulingQueue queue;
        final RequestRouteSelector selector = mock(RequestRouteSelector.class);

        ManualScheduler(boolean alternative) {
            this(alternative, true);
        }

        ManualScheduler(boolean alternative, boolean queued) {
            this(alternative, configuration(queued));
        }

        private ManualScheduler(boolean alternative, FlexlbConfig config) {
            this(alternative, config, mock(EndpointRegistry.class));
        }

        private ManualScheduler(
                boolean alternative, FlexlbConfig config, EndpointRegistry endpoints) {
            this(alternative, config, endpoints, facilities(config, endpoints));
        }

        private ManualScheduler(
                boolean alternative,
                FlexlbConfig config,
                EndpointRegistry endpoints,
                SchedulerTestServices runtime) {
            this.config = config;
            this.runtime = runtime;
            this.lifecycle =
                    new RequestLifecycle(
                            runtime.requests(),
                            runtime.deadlines(),
                            runtime.responseDispatcher(),
                            runtime.executionTracker(),
                            mock(TheoryCacheHitReporter.class));
            this.lifecycle.addPendingEndListener(this::removeRequest);
            queue = alternative ? new ListSchedulingQueue() : new OrderedRequestQueue(false);
            when(selector.selectAndRegister(any(), isNull()))
                    .thenReturn(
                            SelectionResult.rejected(
                                    Response.error(StrategyErrorType.RESOURCE_EXHAUSTED)));
            SchedulerTestServices.bind(this, lifecycle, runtime);
            runtime.registerScheduler(this);
        }

        @Override
        public void start() {}

        @Override
        public void stop() {}

        @Override
        public boolean awaitStopped(long deadlineNanos) {
            return true;
        }

        @Override
        public void scheduleRequest(RequestContext request) {
            synchronized (queue) {
                if (!request.getFuture().isDone() && request.cancellationReason() == null) {
                    queue.add(request);
                }
            }
        }

        @Override
        public void removeRequest(RequestContext request) {
            synchronized (queue) {
                for (var entry : queue.drain()) {
                    if (entry != request) queue.restore(entry);
                }
            }
        }

        @Override
        public void close() {
            SchedulerTestSupport.shutdown(runtime);
        }

        @Override
        public StrategyErrorType schedulingTimeoutError() {
            return config.isQueue()
                    ? StrategyErrorType.QUEUE_TIMEOUT
                    : StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED;
        }

        java.util.concurrent.CompletableFuture<Response> submit(RequestContext context) {
            return SchedulerTestServices.submit(lifecycle, this, context);
        }

        RequestState cancel(String id, CancelReason reason) {
            return lifecycle.cancel(id, reason);
        }

        void onDeadline(ExpirationTimer.Token token, long nowMs) {
            lifecycle.onDeadline(token, nowMs);
        }

        boolean advance() {
            RequestContext selected;
            synchronized (queue) {
                var candidates = queue.scanForPlanningCandidates(1, 1, entry -> true);
                if (candidates.isEmpty()) return false;
                selected = candidates.getFirst();
                queue.remove(selected);
            }
            var routing = lifecycle.tryBeginSelection(selected);
            if (routing == null) return true;
            SelectionResult<RequestRoute, org.flexlb.worker.endpoint.CapacityKey> result;
            try {
                result = selector.selectAndRegister(selected, selected.getRoutingGroup());
            } finally {
                lifecycle.endSelection(routing);
            }
            lifecycle.failBeforeCommit(selected, result.failure());
            return true;
        }

        private static FlexlbConfig configuration(boolean queued) {
            var config = SchedulingTestConfig.newConfig();
            if (!queued) {
                config.setScheduler(org.flexlb.config.ConfigTestSupport.direct());
            }
            return config;
        }

        private static SchedulerTestServices facilities(
                FlexlbConfig config, EndpointRegistry endpoints) {
            var service = mock(ConfigService.class);
            when(service.loadBalanceConfig()).thenReturn(config);
            var runtime =
                    new SchedulerTestServices(
                            new RequestRepository(),
                            endpoints,
                            mock(DeliveryMetricsReporter.class),
                            mock(RequestSchedulerReporter.class),
                            SchedulerTestSupport.dispatcher(),
                            service,
                            mock(EngineGrpcClient.class));
            return runtime;
        }
    }
}
