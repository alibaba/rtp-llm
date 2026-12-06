package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.queue.OrderedRequestQueue;
import org.flexlb.balance.queue.RouteDispatcher;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.strategy.CostBasedPrefillStrategy;
import org.flexlb.balance.strategy.DecodeStrategy;
import org.flexlb.balance.strategy.EncoderStrategy;
import org.flexlb.balance.strategy.PrefillSelectionStrategy;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.VitStrategy;
import org.flexlb.cache.CacheMatchResult;
import org.flexlb.cache.CacheMatchSource;
import org.flexlb.cache.HostCacheMatch;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.cache.metrics.CacheMetricsReporter;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.scheduler.PrefillDispatchConfig;
import org.flexlb.config.service.ModelMetaConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.EndpointTestSupport;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.flexlb.worker.status.TaskInfo;
import org.flexlb.worker.status.TaskPhase;
import org.flexlb.worker.status.WorkerStatusResponse;
import org.flexlb.worker.status.WorkerStatusTestSupport;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.springframework.test.util.ReflectionTestUtils;

import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BooleanSupplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.same;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.when;

/**
 * Deterministic red tests reproducing Block 5 scheduler priority inversion on in-flight queued
 * dispatches, busy-spinning at maxConcurrency < plannerCount, and redundant lower-priority wakeups.
 */
@Timeout(15)
class Block5SchedulerReviewRedTest {
    @Test
    void inFlightQueuedDispatchOfHighPriorityMustBlockLowerPriorityFromStealingDecode()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        var affinity = new org.flexlb.config.routing.RoutingConfig.CacheAffinityConfig();
        affinity.setMinPrefixHitPercent(10);
        config.getRouter().getRoles().getPrefill().getSelection().setCacheAffinity(affinity);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(4L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        try (var f = new Fixture(config, 2, 1, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var d1 = f.decodes.get(0);
            seedSlowSmoothPrefill(p1);
            var p1Floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_500L, 200L)
                            .value();

            // Bias rHigh (seqLen=700) to P1 with 200 hit tokens (28% >= 10% affinity) so it picks
            // P1 while still having 500 computeTokens > SMOOTH deltaTokens to queue in dispatcher.
            f.biasCache(p1, 200, p2, 0);

            var highInSelectRoute = new CountDownLatch(1);
            var releaseHighSelectRoute = new CountDownLatch(1);
            doAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if ("r-high-inflight".equals(ctx.getRequestId())) {
                                    highInSelectRoute.countDown();
                                    releaseHighSelectRoute.await(5, TimeUnit.SECONDS);
                                }
                                return inv.callRealMethod();
                            })
                    .when(f.router)
                    .selectAndRegister(
                            any(RequestContext.class),
                            any(),
                            any(PrefillSelectionStrategy.Assignment.class));

            try {
                // 1. rHigh (prio=90, 800 KV) queues on SMOOTH-paced P1 while Decode has plenty KV.
                var high = request(config, "r-high-inflight", 700L, 90, 100);
                var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(high);
                awaitCondition(() -> f.dispatcherSize() == 1);

                // 2. Decode KV shrinks to 500 (insufficient for rHigh's 800, enough for rLow's
                // 100).
                var dStatus = new WorkerStatusResponse();
                dStatus.setAlive(true);
                dStatus.setTotalKvCacheTokens(1_000L);
                dStatus.setAvailableKvCacheTokens(500L);
                EndpointTestSupport.applyStatus(d1, dStatus).run();

                // 3. Release P1 floor so rHigh pops via pollReady into an in-flight queued
                // dispatch (isQueuedDispatch == true), and pause it before Decode selection.
                p1.releaseRequest(p1Floor);
                assertTrue(
                        highInSelectRoute.await(2, TimeUnit.SECONDS),
                        "rHigh must pop from RouteDispatcher and enter selectAndRegister");

                // 4. Submit rLow (prio=10, 100 KV) targeting idle P2 while rHigh is in flight.
                f.biasCache(p1, 0, p2, 100);
                var low = request(config, "r-low-overtaker", 50L, 10, 50);
                var lowFuture = SchedulerTestServices.entry(f.lifecycle).submit(low);

                // Give scheduler ample time to expose any 1-hop or queued-dispatch overtake.
                Thread.sleep(150L);
                assertFalse(
                        lowFuture.isDone(),
                        "rLow(10) overtook in-flight queued dispatch rHigh(90) and stole Decode"
                                + " capacity while rHigh was selecting Decode");

                releaseHighSelectRoute.countDown();
                // After rHigh hits BLOCKED(DECODE) and parks in RouteDispatcher, rLow must STILL
                // stay blocked behind rHigh(90).
                awaitCondition(() -> f.dispatcherSize() >= 1 && f.executingCount() == 0);
                assertFalse(lowFuture.isDone(), "rLow(10) must remain blocked behind rHigh(90)");
                assertFalse(highFuture.isDone());
            } finally {
                releaseHighSelectRoute.countDown();
                p1.releaseRequest(p1Floor);
            }
        }
    }

    @Test
    void schedulerMustNotBusySpinWhenActiveDispatchesHitMaxConcurrencyWithExpiredTtl()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        // plannerCount = 20 > maxConcurrency = min(20, max(16, 8*2)) = 16
        ReflectionTestUtils.setField(config.getInternalRuntime(), "queuePlannerThreads", 20);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setDecisionBatchSize(8);
        dispatch.setAssignmentTtlMs(150L);
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(100_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.02); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(64);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(64);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(64L);

        var lock = new ObservedSchedulerLock();
        try (var f = new Fixture(config, 1, 1, lock)) {
            var p1 = f.prefills.get(0);
            seedSlowSmoothPrefill(p1);
            var p1Floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_500L, 200L)
                            .value();

            var enteredDispatch = new CountDownLatch(16);
            var releaseDispatches = new CountDownLatch(1);
            doAnswer(
                            inv -> {
                                enteredDispatch.countDown();
                                releaseDispatches.await(5, TimeUnit.SECONDS);
                                return inv.callRealMethod();
                            })
                    .when(f.router)
                    .selectAndRegister(
                            any(RequestContext.class),
                            any(),
                            any(PrefillSelectionStrategy.Assignment.class));

            try {
                // Queue 17 requests in RouteDispatcher while SMOOTH floor holds P1, then release
                // P1 so 16 queued dispatches fill activeDispatches == maxConcurrency while the
                // 17th remains queued until its 25ms assignmentTtlMs expires.
                for (int i = 0; i < 17; i++) {
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "r-queued-" + i, 100L, 50, 0));
                }
                awaitCondition(() -> f.dispatcherSize() == 17);

                p1.releaseRequest(p1Floor);
                assertTrue(
                        enteredDispatch.await(3, TimeUnit.SECONDS),
                        "16 queued dispatches must reach activeDispatches == maxConcurrency");
                awaitCondition(() -> f.dispatcherSize() == 1);

                var dispatcher =
                        (RouteDispatcher) ReflectionTestUtils.getField(f.scheduler, "dispatcher");
                long due = dispatcher.earliestWakeupNanos(Long.MAX_VALUE);
                assertTrue(due != Long.MAX_VALUE, "TTL entry must schedule an expiry wakeup");

                var schedulerThread =
                        (Thread) ReflectionTestUtils.getField(f.scheduler, "schedulerThread");
                var repeatedPolls = new CountDownLatch(32);
                lock.observe(
                        () ->
                                Thread.currentThread() == schedulerThread
                                        && System.nanoTime() - due >= 0L,
                        repeatedPolls::countDown);

                long waitNanos =
                        Math.max(0L, due - System.nanoTime()) + TimeUnit.MILLISECONDS.toNanos(250L);
                assertFalse(
                        repeatedPolls.await(waitNanos, TimeUnit.NANOSECONDS),
                        "scheduling thread busy-spun at 100% CPU when activeDispatches =="
                                + " maxConcurrency < plannerCount and TTL expired");
            } finally {
                releaseDispatches.countDown();
                p1.releaseRequest(p1Floor);
            }
        }
    }

    @Test
    void decodeCapacityEventMustNotWakeLowerPriorityMainQueueWaiterBehindDispatcherHighWaiter()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        var affinity = new org.flexlb.config.routing.RoutingConfig.CacheAffinityConfig();
        affinity.setMinPrefixHitPercent(10);
        config.getRouter().getRoles().getPrefill().getSelection().setCacheAffinity(affinity);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(4L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        try (var f = new Fixture(config, 1, 1, null)) {
            var p1 = f.prefills.get(0);
            var d1 = f.decodes.get(0);
            seedSlowSmoothPrefill(p1);
            var p1Floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_500L, 200L)
                            .value();

            try {
                // 1. Place rHigh(prio=90, 800 KV) into RouteDispatcher(P1) while Decode is free.
                var high = request(config, "r-high-disp-wait", 700L, 90, 100);
                SchedulerTestServices.entry(f.lifecycle).submit(high);
                awaitCondition(() -> f.dispatcherSize() == 1);

                // 2. Shrink Decode KV to 300 (< 800), release P1 floor so rHigh tries Decode,
                // releases P1 PlannedLoad, and parks in OrderedRequestQueue under DECODE.
                var dStatus = new WorkerStatusResponse();
                dStatus.setAlive(true);
                dStatus.setTotalKvCacheTokens(1_000L);
                dStatus.setAvailableKvCacheTokens(300L);
                EndpointTestSupport.applyStatus(d1, dStatus).run();
                p1.releaseRequest(p1Floor);
                awaitCondition(
                        () ->
                                f.dispatcherSize() == 0
                                        && f.orderedQueueSize() == 1
                                        && f.executingCount() == 0
                                        && f.hasParkedDecode());

                // 3. Submit rLow(prio=10, 100 KV): parks in OrderedRequestQueue blocked by rHigh.
                var low = request(config, "r-low-main-parked", 50L, 10, 50);
                SchedulerTestServices.entry(f.lifecycle).submit(low);
                awaitCondition(() -> f.orderedQueueSize() == 2 && f.executingCount() == 0);

                // 4. Observe redundant choosePrefill calls on rLow when Decode frees a small KV
                // slice (400 KV < rHigh's 800 KV).
                var lowReplanCount = new AtomicInteger();
                var counting = new AtomicBoolean(true);
                doAnswer(
                                inv -> {
                                    if (counting.get()) lowReplanCount.incrementAndGet();
                                    return inv.callRealMethod();
                                })
                        .when(f.router)
                        .choosePrefill(same(low), any());

                dStatus.setAvailableKvCacheTokens(400L);
                EndpointTestSupport.applyStatus(d1, dStatus).run();
                Thread.sleep(150L);
                counting.set(false);

                assertEquals(
                        0,
                        lowReplanCount.get(),
                        "Decode release insufficient for higher-priority dispatcher waiter"
                                + " wastefully woke lower-priority main-queue waiter for"
                                + " choosePrefill");
            } finally {
                p1.releaseRequest(p1Floor);
            }
        }
    }

    private static FlexlbConfig baseConfig() {
        var config = SchedulingTestConfig.newConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(25L);
        return config;
    }

    private static RequestContext request(
            FlexlbConfig config, String id, long seqLen, int priority, int maxNewTokens) {
        var ctx = new RequestContext(config);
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

    private static void seedSlowSmoothPrefill(PrefillEndpoint p1) {
        var seed =
                p1.tryRegisterSelection("seed", p1.selectionSnapshot(), 10_000L, 10_000L).value();
        p1.confirmSelection(seed, ignored -> {}, 1L);
        var seedDone = new WorkerStatusResponse();
        seedDone.setAlive(true);
        seedDone.setFinishedTaskInfo(Map.of("seed", finishedTask("seed", 10_000L, 0L, 10_000L)));
        EndpointTestSupport.applyStatus(p1, seedDone).run();

        var active =
                p1.tryRegisterSelection("active", p1.selectionSnapshot(), 100L, 10_000L).value();
        p1.confirmSelection(active, ignored -> {}, 1L);
        var activeRunning = new WorkerStatusResponse();
        activeRunning.setAlive(true);
        activeRunning.setRunningQueryLen(1);
        activeRunning.setRunningTaskInfo(
                Map.of("active", runningTask("active", 100L, 0L, TaskPhase.RUNNING, 10L)));
        EndpointTestSupport.applyStatus(p1, activeRunning).run();
    }

    private static TaskInfo finishedTask(
            String id, long inputLen, long prefixLen, long executionTimeMs) {
        var task = new TaskInfo();
        task.setRequestId(id);
        task.setInputLength(inputLen);
        task.setPrefixLength(prefixLen);
        task.setExecutionTimeMs(executionTimeMs);
        task.setErrorCode(0L);
        return task;
    }

    private static TaskInfo runningTask(
            String id, long inputLen, long prefixLen, TaskPhase phase, long executionTimeMs) {
        var task = new TaskInfo();
        task.setRequestId(id);
        task.setInputLength(inputLen);
        task.setPrefixLength(prefixLen);
        task.setPhase(phase);
        task.setExecutionTimeMs(executionTimeMs);
        return task;
    }

    private static void awaitCondition(BooleanSupplier condition) throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(3_000L);
        while (!condition.getAsBoolean()) {
            assertTrue(System.nanoTime() < deadline, "condition not satisfied within timeout");
            Thread.sleep(5L);
        }
    }

    /**
     * Scheduler lock wrapper that triggers a callback after unlock when a target condition holds.
     */
    private static final class ObservedSchedulerLock extends ReentrantLock {
        private volatile BooleanSupplier condition = () -> false;
        private Runnable afterUnlock;

        @Override
        public void unlock() {
            boolean matches = getHoldCount() == 1 && condition.getAsBoolean();
            super.unlock();
            if (matches) afterUnlock.run();
        }

        void observe(BooleanSupplier condition, Runnable afterUnlock) {
            this.afterUnlock = afterUnlock;
            this.condition = condition;
        }
    }

    /**
     * Minimal multi-worker queued scheduler harness for Block 5 regression tests.
     */
    private static final class Fixture implements AutoCloseable {
        final CapacityNotifier notifier = new CapacityNotifier();
        final EndpointRegistry registry = mock(EndpointRegistry.class);
        final CacheAwareService cache = mock(CacheAwareService.class);
        final List<PrefillEndpoint> prefills = new ArrayList<>();
        final List<DecodeEndpoint> decodes = new ArrayList<>();
        final RequestRouteSelector router;
        final SchedulerTestServices runtime;
        final RequestLifecycle lifecycle;
        final QueuedRequestScheduler scheduler;

        Fixture(
                FlexlbConfig config,
                int prefillCount,
                int decodeCount,
                ObservedSchedulerLock lock) {
            var service = mock(ConfigService.class);
            when(service.loadBalanceConfig()).thenReturn(config);
            var capacity = SchedulingTestConfig.capacity(config);

            for (int i = 0; i < prefillCount; i++) {
                var ws =
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.PREFILL, null, "127.0.0." + (i + 1), 8080, 8081, null);
                var ep =
                        EndpointTestSupport.realPrefill(
                                ws,
                                config,
                                null,
                                new RequestRepository(),
                                mock(DeliveryMetricsReporter.class));
                ReflectionTestUtils.setField(ep, "capacityNotifier", notifier);
                var alive = new WorkerStatusResponse();
                alive.setAlive(true);
                EndpointTestSupport.applyStatus(ep, alive).run();
                prefills.add(ep);
                when(registry.getEndpoint(RoleType.PREFILL, ep.ipPort())).thenReturn(ep);
            }

            for (int i = 0; i < decodeCount; i++) {
                var ws =
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.DECODE, null, "127.0.0." + (10 + i), 8080, 8081, null);
                var ep = EndpointTestSupport.decode(ws, config);
                ReflectionTestUtils.setField(ep, "capacityNotifier", notifier);
                var alive = new WorkerStatusResponse();
                alive.setAlive(true);
                alive.setTotalKvCacheTokens(1_000L);
                alive.setAvailableKvCacheTokens(1_000L);
                EndpointTestSupport.applyStatus(ep, alive).run();
                decodes.add(ep);
                when(registry.getEndpoint(RoleType.DECODE, ep.ipPort())).thenReturn(ep);
            }

            when(registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null)).thenReturn(prefills);
            when(registry.<DecodeEndpoint>endpoints(RoleType.DECODE, null)).thenReturn(decodes);

            var prefillStrategy =
                    new CostBasedPrefillStrategy(
                            service, registry, cache, mock(CacheMetricsReporter.class));
            var decodeStrategy = new DecodeStrategy(service, registry);
            var model = mock(ModelMetaConfig.class);
            when(model.requiredRoles()).thenReturn(List.of(RoleType.PREFILL, RoleType.DECODE));
            this.router =
                    spy(
                            new RequestRouteSelector(
                                    registry,
                                    prefillStrategy,
                                    decodeStrategy,
                                    mock(VitStrategy.class),
                                    mock(EncoderStrategy.class),
                                    model) {
                                @Override
                                public String resolvePolicyGroup(RequestContext context) {
                                    return context.getRoutingGroup();
                                }
                            });

            var engineClient = mock(EngineGrpcClient.class);
            this.runtime =
                    new SchedulerTestServices(
                            new RequestRepository(),
                            registry,
                            mock(DeliveryMetricsReporter.class),
                            mock(RequestSchedulerReporter.class),
                            new EngineRequestCanceller(engineClient),
                            service,
                            engineClient);
            this.lifecycle =
                    runtime.newLifecycle(config, capacity, mock(TheoryCacheHitReporter.class));
            this.scheduler =
                    new QueuedRequestScheduler(
                            config,
                            lifecycle,
                            runtime.requests(),
                            router,
                            RequestPreemptionTestSupport.mock(),
                            notifier,
                            new OrderedRequestQueue(config.isPriorityOrdering()));
            if (lock != null) {
                ReflectionTestUtils.setField(scheduler, "lock", lock);
                ReflectionTestUtils.setField(scheduler, "changed", lock.newCondition());
            }
            SchedulerTestServices.bind(scheduler, lifecycle, runtime);
            runtime.registerScheduler(scheduler);
            scheduler.start();
        }

        @Override
        public void close() {
            for (var p : prefills) EndpointTestSupport.closeAndWait(p);
            for (var d : decodes) EndpointTestSupport.closeAndWait(d);
            runtime.shutdown(ShutdownMode.IMMEDIATE, Duration.ZERO);
        }

        void biasCache(PrefillEndpoint p1, int m1, PrefillEndpoint p2, int m2) {
            var matches = new HashMap<String, Integer>();
            matches.put(p1.ipPort(), m1);
            matches.put(p1.getStatus().getPhysicalIpPort(), m1);
            matches.put(p2.ipPort(), m2);
            matches.put(p2.getStatus().getPhysicalIpPort(), m2);
            when(cache.findMatchingEngines(any()))
                    .thenReturn(
                            new CacheMatchResult(
                                    HostCacheMatch.fromLocalMatches(matches),
                                    CacheMatchSource.LOCAL_SYNC,
                                    0,
                                    1));
        }

        int dispatcherSize() {
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(scheduler, "dispatcher");
            lock.lock();
            try {
                return dispatcher.size();
            } finally {
                lock.unlock();
            }
        }

        int orderedQueueSize() {
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            var queue =
                    (org.flexlb.balance.queue.SchedulingQueue)
                            ReflectionTestUtils.getField(scheduler, "orderedQueue");
            lock.lock();
            try {
                return queue.size();
            } finally {
                lock.unlock();
            }
        }

        int executingCount() {
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            var executing = (Map<?, ?>) ReflectionTestUtils.getField(scheduler, "executing");
            lock.lock();
            try {
                return executing.size();
            } finally {
                lock.unlock();
            }
        }

        boolean hasParkedDecode() {
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            var queue =
                    (org.flexlb.balance.queue.OrderedRequestQueue)
                            ReflectionTestUtils.getField(scheduler, "orderedQueue");
            lock.lock();
            try {
                return !queue.parkedScopes(RoleType.DECODE).isEmpty();
            } finally {
                lock.unlock();
            }
        }
    }
}
