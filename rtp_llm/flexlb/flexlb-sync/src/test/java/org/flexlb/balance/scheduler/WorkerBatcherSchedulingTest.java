package org.flexlb.balance.scheduler;

import org.flexlb.balance.delivery.CapacityBoundary;
import org.flexlb.balance.delivery.DeliveryMetrics;
import org.flexlb.balance.delivery.DeliveryStrategy;
import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.prediction.PrefillTimePredictor;
import org.flexlb.balance.projection.RouteProjection;
import org.flexlb.config.DecisionPolicyConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.testfixture.WorkerStatusResponse;
import org.flexlb.testfixture.WorkerStatusTestFixtures;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.OptionalLong;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BiFunction;
import java.util.function.BooleanSupplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/** Concurrency contracts at the final, threaded Prefill scheduling boundary. */
class WorkerBatcherSchedulingTest {

    private final List<WorkerBatcher> runtimes = new ArrayList<>();

    @AfterEach
    void stopRuntimes() {
        for (WorkerBatcher runtime : runtimes) {
            assertNull(runtime.stopAndAwait());
        }
    }

    @Test
    @Timeout(10)
    void prefillGrantCommitsOneBatchAndKeepsTheCollectionWindowWhenUnderfilled() throws Exception {
        FlexlbConfig config = fixedConfig();
        config.getScheduler().getDecision().setMaxPredictedExecutionMs(0L);
        config.getDispatcher().setPredictivePrefillRefill(true);
        WorkerStatus status = stableStatus();
        when(status.getRole()).thenReturn(RoleType.PREFILL);
        PrefillEndpoint endpoint = stableEndpoint(status);
        DeliveryStrategy delivery = mock(DeliveryStrategy.class);
        WorkerBatcher runtime = runningRuntime(config, endpoint, delivery);
        WorkerStatus observer = WorkerStatus.createDiscovered(RoleType.PREFILL, "test", "127.0.0.1", 8080, 8090, null);
        WorkerStatusResponse report = new WorkerStatusResponse();
        report.setRole(RoleType.PREFILL);
        report.setRunningQueryLen(1);
        runtime.ownedState().reconcileHeartbeat(WorkerStatusTestFixtures.observation(observer, report));
        record GrantedBatch(long grantId, List<ScheduledRequest> items) { }
        var sent = new LinkedBlockingQueue<GrantedBatch>();
        BiFunction<List<ScheduledRequest>, Long, DeliveryStrategy.Transaction> deliveryFor = (group, grantId) -> {
            var transaction = mock(DeliveryStrategy.Transaction.class);
            when(transaction.items()).thenReturn(group);
            when(transaction.commitUnderLock()).thenAnswer(ignored -> {
                group.forEach(item -> assertTrue(runtime.ownedState().terminalizeActiveUnderLock(item)));
                return null;
            });
            doAnswer(ignored -> {
                sent.add(new GrantedBatch(grantId, group));
                return null;
            }).when(transaction).handoff(any(), org.mockito.ArgumentMatchers.anyInt(), any());
            return transaction;
        };
        when(delivery.prepareWithPrefillRefill(anyList(), any(), any(), anyLong(), anyLong()))
                .thenAnswer(call -> deliveryFor.apply(call.getArgument(0), call.getArgument(3)));
        when(delivery.prepare(anyList(), any(), any()))
                .thenAnswer(call -> deliveryFor.apply(call.getArgument(0), 0L));

        long enqueuedAtMs = System.currentTimeMillis();
        ScheduledRequest first = item(config, endpoint, 1L, 50, enqueuedAtMs);
        ScheduledRequest second = item(config, endpoint, 2L, 50, enqueuedAtMs);
        ScheduledRequest third = item(config, endpoint, 3L, 50, enqueuedAtMs);
        assertTrue(runtime.offer(first));
        assertTrue(runtime.offer(second));
        assertTrue(runtime.offer(third));
        awaitCondition(() -> "Waiting for Prefill refill grant".equals(runtime.waitDiagnostics().get("cause")));
        verify(delivery, never()).prepare(anyList(), any(), any());
        verify(delivery, never()).prepareWithPrefillRefill(anyList(), any(), any(), anyLong(), anyLong());

        runtime.applyPrefillRefillGrant(1L, 2, 1L);
        assertEquals(new GrantedBatch(1L, List.of(first)), sent.poll(2, TimeUnit.SECONDS));
        runtime.applyPrefillRefillGrant(1L, 2, 0L);
        assertNull(sent.poll(100, TimeUnit.MILLISECONDS), "replayed grant must not dispatch");
        runtime.applyPrefillRefillGrant(2L, 2, 0L);
        assertEquals(new GrantedBatch(2L, List.of(second, third)), sent.poll(2, TimeUnit.SECONDS));
        assertTrue(runtime.captureQueueSnapshot().items().isEmpty());

        ScheduledRequest fourth = item(config, endpoint, 4L, 50, System.currentTimeMillis());
        ScheduledRequest fifth = item(config, endpoint, 5L, 50, System.currentTimeMillis());
        assertTrue(runtime.offer(fourth));
        runtime.applyPrefillRefillGrant(3L, 2, 0L);
        awaitCondition(() -> "Prefill collection window".equals(runtime.waitDiagnostics().get("cause")));
        assertNull(sent.poll(100, TimeUnit.MILLISECONDS), "a grant with room should collect another request");
        assertTrue(runtime.offer(fifth));
        assertEquals(new GrantedBatch(3L, List.of(fourth, fifth)), sent.poll(2, TimeUnit.SECONDS));

        ScheduledRequest sixth = item(config, endpoint, 6L, 50, System.currentTimeMillis());
        ScheduledRequest seventh = item(config, endpoint, 7L, 50, System.currentTimeMillis());
        assertTrue(runtime.offer(sixth));
        assertTrue(runtime.offer(seventh));
        awaitCondition(() -> "Waiting for Prefill refill grant".equals(runtime.waitDiagnostics().get("cause")));
        report.setRunningQueryLen(0);
        runtime.ownedState().reconcileHeartbeat(WorkerStatusTestFixtures.observation(observer, report));
        assertEquals(new GrantedBatch(0L, List.of(sixth, seventh)), sent.poll(2, TimeUnit.SECONDS));
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void blockedExactHeadWaitsForItsCapacityEventWithoutPolling()
            throws Exception {
        FlexlbConfig config = singleConfig();
        PrefillEndpoint endpoint = stableEndpoint(stableStatus());
        EventDrivenBlock delivery = new EventDrivenBlock();
        WorkerBatcher runtime = runningRuntime(config, endpoint, delivery);
        ScheduledRequest head = item(
                config, endpoint, 1L, 50, System.currentTimeMillis());

        assertTrue(runtime.offer(head));
        await(delivery.firstAttempt);
        await(delivery.firstCapacity.subscribed);

        var firstWait = runtime.waitDiagnostics();
        assertEquals(1, firstWait.get("queueDepth"));
        assertEquals(Map.of(50, 1), firstWait.get("priorityCounts"));
        assertThrows(UnsupportedOperationException.class,
                () -> firstWait.put("cause", "modified"));
        Map<?, ?> firstCounts = (Map<?, ?>) firstWait.get("priorityCounts");
        assertThrows(UnsupportedOperationException.class, firstCounts::clear);
        assertTrue(runtime.offer(item(config, endpoint, 2L, 30, System.currentTimeMillis())));

        TimeUnit.MILLISECONDS.sleep(100L);
        assertEquals(1, delivery.attempts.get(),
                "a capacity miss must not be polled");
        assertSame(head, runtime.captureQueueSnapshot().items().getFirst());

        delivery.firstCapacity.release();
        await(delivery.secondAttempt);
        await(delivery.parkedCapacity.subscribed);
        assertEquals(2, runtime.waitDiagnostics().get("queueDepth"));
        assertEquals(Map.of(50, 1, 30, 1), runtime.waitDiagnostics().get("priorityCounts"));
        assertEquals(1, firstWait.get("queueDepth"), "later decisions must not mutate an earlier snapshot");
        assertTrue(delivery.firstCapacity.listeners.isEmpty());
        assertEquals(1, delivery.parkedCapacity.listeners.size());

        TimeUnit.MILLISECONDS.sleep(100L);
        assertEquals(2, delivery.attempts.get(),
                "one capacity signal must trigger exactly one retry");
        assertSame(head, runtime.captureQueueSnapshot().items().getFirst());
        assertNull(runtime.stopAndAwait());
        assertTrue(delivery.parkedCapacity.listeners.isEmpty());
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void failedListenerRemovalStillReleasesQueueLock() throws Exception {
        FlexlbConfig config = singleConfig();
        PrefillEndpoint endpoint = stableEndpoint(stableStatus());
        EventDrivenBlock delivery = new EventDrivenBlock();
        WorkerBatcher runtime = runningRuntime(config, endpoint, delivery);
        assertTrue(runtime.offer(item(
                config, endpoint, 12L, 50, System.currentTimeMillis())));
        await(delivery.firstCapacity.subscribed);
        delivery.firstCapacity.removeFailure =
                new IllegalStateException("listener removal failed");

        // Release on this thread; removal runs on the scheduling thread.
        delivery.firstCapacity.release();
        await(delivery.firstCapacity.removed);
        CompletableFuture.supplyAsync(runtime::captureQueueSnapshot)
                .get(2, TimeUnit.SECONDS);
        assertNull(runtime.stopAndAwait());
        assertTrue(runtime.captureQueueSnapshot().items().isEmpty());
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void projectionCacheTracksCapacityBlockAndWake() {
        FlexlbConfig config = singleConfig();
        PrefillEndpoint endpoint = stableEndpoint(stableStatus());
        ProjectionCacheBlock delivery = new ProjectionCacheBlock();
        WorkerBatcher runtime = runningRuntime(config, endpoint, delivery);
        ScheduledRequest head = item(
                config, endpoint, 11L, 50, System.currentTimeMillis());

        try {
            assertTrue(runtime.offer(head));
            await(delivery.firstPrepareEntered);
            assertNull(runtime.captureRouteProjectionInputs()
                    .queue().admissionBlock(),
                    "cache is warmed before the delivery miss is published");

            delivery.allowFirstPrepare.countDown();
            await(delivery.firstCapacity.subscribed);
            assertNotNull(runtime.captureRouteProjectionInputs()
                    .queue().admissionBlock(),
                    "publishing the block must invalidate the warm cache");

            delivery.firstCapacity.release();
            await(delivery.secondPrepareEntered);
            assertNull(runtime.captureRouteProjectionInputs()
                    .queue().admissionBlock(),
                    "capacity wake must invalidate the cached block");
        } finally {
            delivery.allowFirstPrepare.countDown();
            delivery.allowSecondPrepare.countDown();
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void deliveryOnlyWaitKeepsBacklogSelectable() throws Exception {
        FlexlbConfig config = singleConfig();
        PrefillEndpoint endpoint = stableEndpoint(stableStatus());
        EventDrivenBlock delivery = new EventDrivenBlock(true);
        WorkerBatcher runtime = runningRuntime(config, endpoint, delivery);
        long now = System.currentTimeMillis();
        ScheduledRequest head = item(config, endpoint, 21L, 50, now);

        assertTrue(runtime.offer(head));
        await(delivery.firstCapacity.subscribed);
        RouteProjection.Inputs inputs = runtime.captureRouteProjectionInputs();
        assertNotNull(inputs.queue().admissionBlock());
        assertNull(inputs.queue().admissionBlock().semantics(),
                "batch capacity waits must not impose publication restrictions");
        RouteProjection.DeliveryProjection projection = new BatchDeliveryStrategy(
                () -> { throw new AssertionError("projection cannot prepare delivery"); },
                () -> 0L, mock(RequestRegistry.class), mock(DeliveryMetrics.class))
                .projectionPolicy();
        RouteProjection.Candidate candidate = RouteProjection.project(
                inputs, new RouteProjection.Probe(22L, 50, now + 1L, Long.MAX_VALUE, 10L, 0L, 0L),
                endpoint.getPredictor().evaluator(), projection, now);
        assertTrue(candidate.hasPrediction(),
                "a delivery-only wait must leave incoming backlog selectable");

        ScheduledRequest backlog = item(config, endpoint, 22L, 50, now + 1L);
        assertTrue(runtime.offer(backlog));
        TimeUnit.MILLISECONDS.sleep(100L);
        assertEquals(1, delivery.attempts.get(),
                "publishing backlog must not retry the capacity-blocked head");
        assertEquals(List.of(head, backlog), runtime.captureQueueSnapshot().items());
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void concurrentReadersShareOneVersionWithoutHoldingQueueLock() throws Exception {
        FlexlbConfig config = singleConfig();
        PrefillEndpoint endpoint = stableEndpoint(stableStatus());
        ProjectionCacheBlock delivery = new ProjectionCacheBlock();
        WorkerBatcher runtime = runningRuntime(config, endpoint, delivery);
        ScheduledRequest head = spy(item(config, endpoint, 13L, 50, System.currentTimeMillis()));
        CountDownLatch materializing = new CountDownLatch(1);
        CountDownLatch finish = new CountDownLatch(1);
        doAnswer(invocation -> {
            if (Thread.currentThread().getName().startsWith("projection-reader")) {
                materializing.countDown();
                await(finish);
            }
            return invocation.callRealMethod();
        }).when(head).seqLen();
        try (var readers = java.util.concurrent.Executors.newFixedThreadPool(
                16, Thread.ofPlatform().name("projection-reader-", 0).factory())) {
            assertTrue(runtime.offer(head));
            await(delivery.firstPrepareEntered);
            var first = readers.submit(runtime::captureRouteProjectionInputs);
            await(materializing);
            var started = new CountDownLatch(15);
            var followers = new java.util.ArrayList<java.util.concurrent.Future<RouteProjection.Inputs>>();
            for (int i = 0; i < 15; i++) {
                followers.add(readers.submit(() -> {
                    started.countDown();
                    return runtime.captureRouteProjectionInputs();
                }));
            }
            await(started);
            // A normal queue reader must progress while materialization is blocked.
            CompletableFuture.supplyAsync(runtime::captureQueueSnapshot).get(2, TimeUnit.SECONDS);
            finish.countDown();
            var shared = first.get(2, TimeUnit.SECONDS);
            for (var follower : followers) {
                org.junit.jupiter.api.Assertions.assertSame(shared, follower.get(2, TimeUnit.SECONDS));
            }
        } finally {
            finish.countDown();
            delivery.allowFirstPrepare.countDown();
            delivery.allowSecondPrepare.countDown();
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void capacityBlockInvalidatesAnUnfinishedProjectionCapture() throws Exception {
        FlexlbConfig config = singleConfig();
        PrefillEndpoint endpoint = stableEndpoint(stableStatus());
        ProjectionCacheBlock delivery = new ProjectionCacheBlock();
        WorkerBatcher runtime = runningRuntime(config, endpoint, delivery);
        ScheduledRequest head = spy(item(
                config, endpoint, 12L, 50, System.currentTimeMillis()));
        AtomicReference<Thread> capturingThread = new AtomicReference<>();
        CountDownLatch materializingSnapshot = new CountDownLatch(1);
        CountDownLatch finishSnapshot = new CountDownLatch(1);
        doAnswer(invocation -> {
            if (Thread.currentThread() == capturingThread.get()) {
                materializingSnapshot.countDown();
                await(finishSnapshot);
            }
            return invocation.callRealMethod();
        }).when(head).seqLen();

        try {
            assertTrue(runtime.offer(head));
            await(delivery.firstPrepareEntered);
            CompletableFuture<RouteProjection.Inputs> oldCapture =
                    CompletableFuture.supplyAsync(() -> {
                        capturingThread.set(Thread.currentThread());
                        return runtime.captureRouteProjectionInputs();
                    });
            await(materializingSnapshot);
            delivery.allowFirstPrepare.countDown();
            await(delivery.firstCapacity.subscribed);
            finishSnapshot.countDown();
            assertNull(oldCapture.get(2, TimeUnit.SECONDS).queue().admissionBlock(),
                    "the snapshot was taken before the block was published");
            assertNotNull(runtime.captureRouteProjectionInputs().queue().admissionBlock(),
                    "a late snapshot must not overwrite capacity-block invalidation");
        } finally {
            finishSnapshot.countDown();
            delivery.allowFirstPrepare.countDown();
            delivery.allowSecondPrepare.countDown();
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void removingCapturedMemberDuringPredictionInvalidatesWholeSelection()
            throws Exception {
        FlexlbConfig config = fixedConfig();
        CountDownLatch firstStatusRead = new CountDownLatch(1);
        CountDownLatch allowFirstStatusRead = new CountDownLatch(1);
        WorkerStatus status = gatedFirstStatusRead(
                firstStatusRead, allowFirstStatusRead);
        PrefillEndpoint endpoint = stableEndpoint(status);
        PredictionGate delivery = new PredictionGate();
        WorkerBatcher runtime = runningRuntime(config, endpoint, delivery);
        long now = System.currentTimeMillis();
        ScheduledRequest first = item(config, endpoint, 1L, 50, now);
        ScheduledRequest revoked = item(config, endpoint, 2L, 50, now + 1L);

        try {
            assertTrue(runtime.offer(first));
            await(firstStatusRead);
            assertTrue(runtime.offer(revoked));
            allowFirstStatusRead.countDown();
            await(delivery.groupPredictionEntered);

            assertTrue(runtime.removeQueued(
                    revoked, "test revoke during prediction"));
            delivery.allowGroupPrediction.countDown();
            await(delivery.nextDecisionStarted);

            assertEquals(0, delivery.prepareCalls.get(),
                    "a selection containing a revoked identity cannot prepare");
            List<ScheduledRequest> remaining =
                    runtime.captureQueueSnapshot().items();
            assertEquals(1, remaining.size());
            assertSame(first, remaining.getFirst());
        } finally {
            allowFirstStatusRead.countDown();
            delivery.allowGroupPrediction.countDown();
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void decodeRecoveryBeforeWindowWaitRegistrationIsNotLost() throws Exception {
        try (DecodeWindowFixture fixture = new DecodeWindowFixture()) {
            // The worker has produced its one-member window decision, but has
            // not registered that wait yet. Its head remains B after C recovers.
            fixture.thirdReady.set(true);
            fixture.thirdListeners.forEach(Runnable::run);
            fixture.allowWait.countDown();

            await(fixture.delivery.prepared);
            assertEquals(List.of(fixture.second, fixture.third),
                    fixture.delivery.selected.get());
            assertEquals(1, fixture.delivery.prepareCalls.get());
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void decodeRecoveryExtendsWindowWithoutChangingHead() throws Exception {
        try (DecodeWindowFixture fixture = new DecodeWindowFixture()) {
            fixture.allowWait.countDown();
            fixture.awaitSleeping();
            assertEquals(0, fixture.delivery.prepareCalls.get());

            fixture.thirdReady.set(true);
            fixture.thirdListeners.forEach(Runnable::run);

            await(fixture.delivery.prepared);
            assertEquals(List.of(fixture.second, fixture.third),
                    fixture.delivery.selected.get());
            assertEquals(1, fixture.delivery.prepareCalls.get());
        }
    }

    @Test
    @Timeout(value = 10, unit = TimeUnit.SECONDS)
    void unchangedDecodeNotificationsKeepWindowPredictionAndProjectionCached()
            throws Exception {
        try (DecodeWindowFixture fixture = new DecodeWindowFixture()) {
            fixture.allowWait.countDown();
            fixture.awaitSleeping();
            assertEquals(1, fixture.firstListeners.size());
            assertEquals(1, fixture.secondListeners.size());
            assertEquals(1, fixture.thirdListeners.size());
            RouteProjection.Inputs inputs = fixture.runtime.captureRouteProjectionInputs();
            int predictions = fixture.delivery.predictions.get();

            for (int notification = 0; notification < 10; notification++) {
                fixture.thirdListeners.forEach(Runnable::run);
                fixture.firstListeners.forEach(Runnable::run);
            }
            TimeUnit.MILLISECONDS.sleep(100L);

            assertEquals(predictions, fixture.delivery.predictions.get(),
                    "unchanged Decode readiness must not repeat group prediction");
            assertEquals(0, fixture.delivery.prepareCalls.get());
            assertSame(inputs, fixture.runtime.captureRouteProjectionInputs(),
                    "a local strategy wake must not invalidate route projection inputs");
            assertNull(fixture.runtime.stopAndAwait());
            assertTrue(fixture.firstListeners.isEmpty());
            assertTrue(fixture.secondListeners.isEmpty());
            assertTrue(fixture.thirdListeners.isEmpty());
        }
    }

    /** A waits for D1; B is ready; C can make B's fixed window full. */
    private final class DecodeWindowFixture implements AutoCloseable {
        private final CopyOnWriteArrayList<Runnable> firstListeners = new CopyOnWriteArrayList<>();
        private final CopyOnWriteArrayList<Runnable> secondListeners = new CopyOnWriteArrayList<>();
        private final CopyOnWriteArrayList<Runnable> thirdListeners = new CopyOnWriteArrayList<>();
        private final AtomicBoolean thirdReady = new AtomicBoolean();
        private final CountDownLatch allowWait = new CountDownLatch(1);
        private final CountDownLatch leftWaitBoundary = new CountDownLatch(1);
        private final AtomicReference<Thread> worker = new AtomicReference<>();
        private final WindowDelivery delivery = new WindowDelivery();
        private final WorkerBatcher runtime;
        private final ScheduledRequest second;
        private final ScheduledRequest third;

        private DecodeWindowFixture() {
            FlexlbConfig config = fixedConfig();
            CountDownLatch statusRead = new CountDownLatch(1);
            CountDownLatch allowStatusRead = new CountDownLatch(1);
            PrefillEndpoint endpoint = stableEndpoint(
                    gatedFirstStatusRead(statusRead, allowStatusRead));
            runtime = runningRuntime(config, endpoint, delivery);
            long now = System.currentTimeMillis();
            ScheduledRequest first = decodeItem(config, endpoint, 101L, now,
                    new AtomicBoolean(), decode(firstListeners));
            DecodeEndpoint secondDecode = decode(secondListeners);
            second = decodeItem(config, endpoint, 102L, now + 1L,
                    new AtomicBoolean(true), secondDecode);
            third = decodeItem(config, endpoint, 103L, now + 2L,
                    thirdReady, decode(thirdListeners));
            CountDownLatch beforeWait = new CountDownLatch(1);
            AtomicBoolean firstWait = new AtomicBoolean(true);
            doAnswer(invocation -> {
                if (Thread.currentThread().isVirtual()) {
                    worker.set(Thread.currentThread());
                    if (firstWait.compareAndSet(true, false)) {
                        beforeWait.countDown();
                        await(allowWait);
                        leftWaitBoundary.countDown();
                    }
                }
                return secondDecode;
            }).when(second).decodeEp();
            try {
                assertTrue(runtime.offer(first));
                await(statusRead);
                assertTrue(runtime.offer(second));
                assertTrue(runtime.offer(third));
            } finally {
                allowStatusRead.countDown();
            }
            await(beforeWait);
        }

        private void awaitSleeping() throws Exception {
            await(leftWaitBoundary);
            awaitCondition(() -> {
                Thread current = worker.get();
                return current != null && current.getState() == Thread.State.TIMED_WAITING;
            });
        }

        @Override
        public void close() {
            allowWait.countDown();
        }
    }

    private static ScheduledRequest decodeItem(
            FlexlbConfig config, PrefillEndpoint endpoint, long requestId,
            long enqueuedAtMs, AtomicBoolean ready, DecodeEndpoint decode) {
        ScheduledRequest item = spy(item(config, endpoint, requestId, 50, enqueuedAtMs));
        doAnswer(invocation -> ready.get()).when(item).decodeReadyForDispatch();
        doAnswer(invocation -> decode).when(item).decodeEp();
        return item;
    }

    private static DecodeEndpoint decode(CopyOnWriteArrayList<Runnable> listeners) {
        DecodeEndpoint endpoint = mock(DecodeEndpoint.class);
        doAnswer(invocation -> {
            listeners.add(invocation.getArgument(0));
            return null;
        }).when(endpoint).addEngineDispatchCapacityListener(
                org.mockito.ArgumentMatchers.any(Runnable.class));
        doAnswer(invocation -> {
            listeners.remove(invocation.<Runnable>getArgument(0));
            return null;
        }).when(endpoint).removeEngineDispatchCapacityListener(
                org.mockito.ArgumentMatchers.any(Runnable.class));
        return endpoint;
    }

    private static void awaitCondition(BooleanSupplier condition) throws Exception {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2L);
        while (!condition.getAsBoolean() && System.nanoTime() < deadline) {
            TimeUnit.MILLISECONDS.sleep(1L);
        }
        assertTrue(condition.getAsBoolean(), "worker did not enter its strategy wait");
    }

    private static final class WindowDelivery extends BoundaryDelivery {
        private final AtomicInteger predictions = new AtomicInteger();
        private final AtomicInteger prepareCalls = new AtomicInteger();
        private final AtomicReference<List<ScheduledRequest>> selected = new AtomicReference<>();
        private final CountDownLatch prepared = new CountDownLatch(1);
        private final TestAvailability capacity = new TestAvailability();

        @Override
        public double projectGroupDurationMs(List<ScheduledRequest> items,
                                            PrefillTimePredictor.Evaluator evaluator) {
            predictions.incrementAndGet();
            return items.size() * 100.0;
        }

        @Override
        public Transaction prepare(List<ScheduledRequest> candidates,
                                   PrefillTimePredictor.Evaluator evaluator,
                                   OptionalLong plannedPrediction) {
            prepareCalls.incrementAndGet();
            selected.set(List.copyOf(candidates));
            prepared.countDown();
            return WorkerBatcherTestSupport.boundaryOnly(
                    candidates.getFirst(), unavailable(capacity));
        }
    }

    private WorkerBatcher runningRuntime(
            FlexlbConfig config,
            PrefillEndpoint endpoint,
            DeliveryStrategy delivery) {
        WorkerBatcher runtime = new WorkerBatcher(
                "scheduling-test", endpoint, config, delivery,
                mock(EndpointEventProjector.class));
        runtimes.add(runtime);
        runtime.start();
        return runtime;
    }

    private static FlexlbConfig singleConfig() {
        FlexlbConfig config = org.flexlb.balance.scheduler.SchedulingTestConfig.newConfig();
        SchedulingTestConfig.useFifoQueue(config);
        SchedulingTestConfig.useSingleDecision(config);
        SchedulingTestConfig.useBatchDispatcher(config);
        return config;
    }

    private static FlexlbConfig fixedConfig() {
        FlexlbConfig config = org.flexlb.balance.scheduler.SchedulingTestConfig.newConfig();
        SchedulingTestConfig.useFifoQueue(config);
        DecisionPolicyConfig decision =
                SchedulingTestConfig.useFixedWindowDecision(config);
        decision.setMaxRequests(2);
        decision.setMaxCollectionWaitMs(60_000L);
        decision.setMaxPredictedExecutionMs(500L);
        SchedulingTestConfig.useBatchDispatcher(config);
        return config;
    }

    private static ScheduledRequest item(
            FlexlbConfig config,
            PrefillEndpoint endpoint,
            long requestId,
            int priority,
            long enqueuedAtMs) {
        Request request = new Request();
        request.setRequestId(requestId);
        request.setPriority(priority);
        request.setSeqLen(10L);
        BalanceContext context = new BalanceContext(config);
        context.setRequest(request);
        context.setSchedulingMetadata(
                SchedulingMetadata.explicit(priority, Long.MAX_VALUE));
        return new ScheduledRequest(
                context,
                new CompletableFuture<Response>(),
                null,
                null,
                null,
                endpoint,
                null,
                null,
                enqueuedAtMs);
    }

    private static PrefillEndpoint stableEndpoint(WorkerStatus status) {
        PrefillTimePredictor predictor = mock(PrefillTimePredictor.class);
        when(predictor.evaluator())
                .thenReturn(mock(PrefillTimePredictor.Evaluator.class));
        PrefillEndpoint endpoint = mock(PrefillEndpoint.class);
        when(endpoint.getStatus()).thenReturn(status);
        when(endpoint.getPredictor()).thenReturn(predictor);
        return endpoint;
    }

    private static WorkerStatus stableStatus() {
        WorkerStatus status = mock(WorkerStatus.class);
        when(status.committedEngineObservation()).thenReturn(capacity());
        return status;
    }

    private static WorkerStatus gatedFirstStatusRead(
            CountDownLatch entered,
            CountDownLatch proceed) {
        WorkerStatus status = mock(WorkerStatus.class);
        AtomicBoolean first = new AtomicBoolean(true);
        when(status.committedEngineObservation()).thenAnswer(ignored -> {
            if (first.compareAndSet(true, false)) {
                entered.countDown();
                await(proceed);
            }
            return capacity();
        });
        return status;
    }

    private static WorkerStatus.EngineObservation capacity() {
        return new WorkerStatus.EngineObservation(
                RoleType.PREFILL,
                null,
                0L,
                0L,
                Map.of(),
                0.0,
                0L,
                0L,
                0L,
                0L,
                0L,
                1_000_000L,
                0L,
                0L);
    }

    private static void await(CountDownLatch latch) {
        try {
            assertTrue(latch.await(5, TimeUnit.SECONDS),
                    "worker did not reach the expected boundary");
        } catch (InterruptedException interruption) {
            Thread.currentThread().interrupt();
            throw new AssertionError(
                    "interrupted while awaiting worker boundary",
                    interruption);
        }
    }

    private static CapacityBoundary unavailable(
            CapacityBoundary.Availability availability) {
        return CapacityBoundary.unavailable(
                availability,
                new RouteProjection.AdmissionBlockSemantics(
                        "TEST_CAPACITY",
                        RouteProjection.AfterProbeAdmission.BLOCKED,
                        "TEST_CAPACITY"));
    }

    private abstract static class BoundaryDelivery implements DeliveryStrategy {

        @Override
        public double projectGroupDurationMs(
                List<ScheduledRequest> items,
                PrefillTimePredictor.Evaluator evaluator) {
            return 0.0;
        }

        @Override
        public RouteProjection.DeliveryProjection projectionPolicy() {
            return mock(RouteProjection.DeliveryProjection.class);
        }
    }

    private static final class EventDrivenBlock extends BoundaryDelivery {

        private final boolean deliveryOnly;
        private final TestAvailability firstCapacity = new TestAvailability();
        private final TestAvailability parkedCapacity = new TestAvailability();
        private final AtomicInteger attempts = new AtomicInteger();
        private final CountDownLatch firstAttempt = new CountDownLatch(1);
        private final CountDownLatch secondAttempt = new CountDownLatch(1);

        private EventDrivenBlock() {
            this(false);
        }

        private EventDrivenBlock(boolean deliveryOnly) {
            this.deliveryOnly = deliveryOnly;
        }

        private CapacityBoundary boundary(TestAvailability availability) {
            return deliveryOnly
                    ? CapacityBoundary.deliveryUnavailable(availability)
                    : unavailable(availability);
        }

        @Override
        public Transaction prepare(
                List<ScheduledRequest> candidates,
                PrefillTimePredictor.Evaluator evaluator,
                OptionalLong plannedPrediction) {
            int attempt = attempts.incrementAndGet();
            if (attempt == 1) {
                firstAttempt.countDown();
                return WorkerBatcherTestSupport.boundaryOnly(
                        candidates.getFirst(), boundary(firstCapacity));
            }
            secondAttempt.countDown();
            return WorkerBatcherTestSupport.boundaryOnly(
                    candidates.getFirst(), boundary(parkedCapacity));
        }
    }

    private static final class ProjectionCacheBlock extends BoundaryDelivery {

        private final TestAvailability firstCapacity = new TestAvailability();
        private final TestAvailability parkedCapacity = new TestAvailability();
        private final CountDownLatch firstPrepareEntered = new CountDownLatch(1);
        private final CountDownLatch allowFirstPrepare = new CountDownLatch(1);
        private final CountDownLatch secondPrepareEntered = new CountDownLatch(1);
        private final CountDownLatch allowSecondPrepare = new CountDownLatch(1);
        private final AtomicInteger attempts = new AtomicInteger();

        @Override
        public Transaction prepare(
                List<ScheduledRequest> candidates,
                PrefillTimePredictor.Evaluator evaluator,
                OptionalLong plannedPrediction) {
            if (attempts.incrementAndGet() == 1) {
                firstPrepareEntered.countDown();
                await(allowFirstPrepare);
                return WorkerBatcherTestSupport.boundaryOnly(
                        candidates.getFirst(), unavailable(firstCapacity));
            }
            secondPrepareEntered.countDown();
            await(allowSecondPrepare);
            return WorkerBatcherTestSupport.boundaryOnly(
                    candidates.getFirst(), unavailable(parkedCapacity));
        }
    }

    private static final class PredictionGate extends BoundaryDelivery {

        private final CountDownLatch groupPredictionEntered =
                new CountDownLatch(1);
        private final CountDownLatch allowGroupPrediction =
                new CountDownLatch(1);
        private final CountDownLatch nextDecisionStarted =
                new CountDownLatch(1);
        private final AtomicBoolean groupPredictionReturned =
                new AtomicBoolean();
        private final AtomicInteger prepareCalls = new AtomicInteger();

        @Override
        public Transaction prepare(
                List<ScheduledRequest> candidates,
                PrefillTimePredictor.Evaluator evaluator,
                OptionalLong plannedPrediction) {
            prepareCalls.incrementAndGet();
            return WorkerBatcherTestSupport.boundaryOnly(
                    candidates.getFirst(),
                    unavailable(new TestAvailability()));
        }

        @Override
        public double projectGroupDurationMs(
                List<ScheduledRequest> items,
                PrefillTimePredictor.Evaluator evaluator) {
            if (groupPredictionReturned.get()) {
                nextDecisionStarted.countDown();
            }
            if (items.size() == 2) {
                groupPredictionEntered.countDown();
                await(allowGroupPrediction);
                groupPredictionReturned.set(true);
            }
            return 100.0;
        }
    }

    private static final class TestAvailability
            implements CapacityBoundary.Availability {

        private final AtomicBoolean available = new AtomicBoolean();
        private final CopyOnWriteArrayList<Runnable> listeners =
                new CopyOnWriteArrayList<>();
        private final CountDownLatch subscribed = new CountDownLatch(1);
        private final CountDownLatch removed = new CountDownLatch(1);
        private volatile RuntimeException removeFailure;

        @Override
        public boolean isAvailable() {
            return available.get();
        }

        @Override
        public void addListener(Runnable listener) {
            listeners.add(listener);
            subscribed.countDown();
        }

        @Override
        public void removeListener(Runnable listener) {
            listeners.remove(listener);
            removed.countDown();
            if (removeFailure != null) {
                throw removeFailure;
            }
        }

        void release() {
            available.set(true);
            listeners.forEach(Runnable::run);
        }
    }
}
