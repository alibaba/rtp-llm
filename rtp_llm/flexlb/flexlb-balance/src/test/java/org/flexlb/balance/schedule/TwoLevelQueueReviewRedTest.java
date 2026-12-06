package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.queue.OrderedRequestQueue;
import org.flexlb.balance.queue.RouteDispatcher;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.strategy.CostBasedPrefillStrategy;
import org.flexlb.balance.strategy.DecodeStrategy;
import org.flexlb.balance.strategy.EncoderStrategy;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.VitStrategy;
import org.flexlb.cache.CacheMatchResult;
import org.flexlb.cache.CacheMatchSource;
import org.flexlb.cache.HostCacheMatch;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.cache.metrics.CacheMetricsReporter;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.scheduler.PreemptionConfig;
import org.flexlb.config.scheduler.PreemptionStage;
import org.flexlb.config.scheduler.PrefillDispatchConfig;
import org.flexlb.config.service.ModelMetaConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.EndpointTestSupport;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.flexlb.worker.status.TaskInfo;
import org.flexlb.worker.status.TaskPhase;
import org.flexlb.worker.status.WorkerStatusResponse;
import org.flexlb.worker.status.WorkerStatusTestSupport;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.Mockito;
import org.springframework.test.util.ReflectionTestUtils;

import java.lang.reflect.Modifier;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BooleanSupplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.same;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Deterministic red tests reproducing scheduling, multi-group isolation, preemption cancellation,
 * and lifecycle concurrency defects found during the RouteDispatcher + RequestLifecycle review.
 */
@Timeout(15)
class TwoLevelQueueReviewRedTest {
    @Test
    void cancellingRequestWaitingInDecodePreemptionImmediatelyDrainsPreemptionAndCompletesFuture()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        var preemptionConfig = new PreemptionConfig();
        preemptionConfig.setAllowedPreemptionStages(Set.of(PreemptionStage.DECODE_ENGINE_OWNED));
        preemptionConfig.setTimeoutMs(5_000L);
        config.queueScheduler().getOrdering().getPriority().setPreemption(preemptionConfig);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(4);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new Fixture(config, 1, 1, null, null, true)) {
            var decode = f.decodes.get(0);
            var low = request(config, "r-low-victim", 100L, 10, null);
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(low)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());

            var decodeRunning = new WorkerStatusResponse();
            decodeRunning.setAlive(true);
            decodeRunning.setTotalKvCacheTokens(100_000L);
            decodeRunning.setAvailableKvCacheTokens(99_000L);
            decodeRunning.setRunningQueryLen(1);
            decodeRunning.setRunningTaskInfo(
                    Map.of(
                            "r-low-victim",
                            runningTask("r-low-victim", 100L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(decode, decodeRunning).run();

            var high = request(config, "r-high-preempt-cancel", 100L, 90, null);
            var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(high);
            awaitCondition(
                    () ->
                            low.cancellationReason() == CancelReason.PRIORITY_PREEMPTED
                                    && !f.preemption.isIdle());

            // Cancel rHigh while Decode has not yet released rLow: RequestLifecycle must notify
            // scheduler.removeRequest(high) -> preemption.cancel(high) immediately instead of
            // hanging until the 60s periodic check.

            f.lifecycle.cancel(high, CancelReason.CLIENT_CANCELLED);
            var resp = highFuture.get(1, TimeUnit.SECONDS);
            assertFalse(resp.isSuccess());
            assertEquals(StrategyErrorType.REQUEST_CANCELLED.getErrorCode(), resp.getCode());
            awaitCondition(f.preemption::isIdle, 1_000L);
        }
    }

    @Test
    void schedulingDeadlineDuringDecodePreemptionImmediatelyDrainsPreemptionAndCompletesFuture()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        var preemptionConfig = new PreemptionConfig();
        preemptionConfig.setAllowedPreemptionStages(Set.of(PreemptionStage.DECODE_ENGINE_OWNED));
        preemptionConfig.setTimeoutMs(5_000L);
        config.queueScheduler().getOrdering().getPriority().setPreemption(preemptionConfig);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(4);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new Fixture(config, 1, 1, null, null, true)) {
            var decode = f.decodes.get(0);
            var low = request(config, "r-low-victim-dl", 100L, 10, null);
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(low)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());

            var decodeRunning = new WorkerStatusResponse();
            decodeRunning.setAlive(true);
            decodeRunning.setTotalKvCacheTokens(100_000L);
            decodeRunning.setAvailableKvCacheTokens(99_000L);
            decodeRunning.setRunningQueryLen(1);
            decodeRunning.setRunningTaskInfo(
                    Map.of(
                            "r-low-victim-dl",
                            runningTask("r-low-victim-dl", 100L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(decode, decodeRunning).run();

            var high = request(config, "r-high-preempt-timeout", 100L, 90, null);
            high.setSchedulingMetadata(
                    SchedulingMetadata.of(90, null, System.currentTimeMillis() + 30_000L, 50));
            var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(high);
            awaitCondition(
                    () ->
                            low.cancellationReason() == CancelReason.PRIORITY_PREEMPTED
                                    && !f.preemption.isIdle());

            var deadlineToken = high.deadlines().request();
            assertNotNull(deadlineToken);
            f.lifecycle.onDeadline(deadlineToken, deadlineToken.atMs());

            var resp = highFuture.get(1, TimeUnit.SECONDS);
            assertFalse(resp.isSuccess());
            assertEquals(StrategyErrorType.QUEUE_TIMEOUT.getErrorCode(), resp.getCode());
            awaitCondition(f.preemption::isIdle, 1_000L);
        }
    }

    @Test
    void highPriorityPlannerReclaimsThePlanMadeWhileItWasSelecting() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var decode = f.decodes.get(0);
            var dOcc =
                    decode.tryRegisterSelection("d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();

            // Park rHigh(prio=90) on Decode backpressure.
            var rHigh = request(config, "r-high-probe", 500L, 90, null);
            var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(rHigh);
            awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);

            // Let the low-priority planner finish selecting while the high-priority planner is
            // paused.
            var highEnteredPlan = new CountDownLatch(1);
            var releaseHighPlan = new CountDownLatch(1);
            var lowPlanCalls = new java.util.concurrent.atomic.AtomicInteger();
            doAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if ("r-high-probe".equals(ctx.getRequestId())) {
                                    highEnteredPlan.countDown();
                                    releaseHighPlan.await(3, TimeUnit.SECONDS);
                                } else if ("r-low-latecomer".equals(ctx.getRequestId())) {
                                    lowPlanCalls.incrementAndGet();
                                }
                                return inv.callRealMethod();
                            })
                    .when(f.router)
                    .choosePrefill(any(), any());

            try {
                decode.releaseRequest(dOcc);
                assertTrue(
                        highEnteredPlan.await(2, TimeUnit.SECONDS),
                        "rHigh must wake and enter choosePrefill");

                var rLow = request(config, "r-low-latecomer", 500L, 10, null);
                var lowFuture = SchedulerTestServices.entry(f.lifecycle).submit(rLow);
                awaitCondition(() -> lowPlanCalls.get() == 1 && f.dispatcherSize() == 1);
                assertFalse(lowFuture.isDone());

                releaseHighPlan.countDown();
                assertTrue(
                        highFuture.get(2, TimeUnit.SECONDS).isSuccess(),
                        "rHigh(90) must win the sole Decode slot");
                assertFalse(lowFuture.isDone(), "rLow(10) must wait behind rHigh(90)");
            } finally {
                releaseHighPlan.countDown();
            }
        }
    }

    @Test
    void equalPriorityPlannerCanFinishWhileAnEarlierPlannerIsPaused() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var decode = f.decodes.get(0);
            var dOcc =
                    decode.tryRegisterSelection("d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();

            var rOlder = request(config, "r-older-probe", 500L, 50, null);
            var olderFuture = SchedulerTestServices.entry(f.lifecycle).submit(rOlder);
            awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);

            var olderEnteredPlan = new CountDownLatch(1);
            var releaseOlderPlan = new CountDownLatch(1);
            doAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if ("r-older-probe".equals(ctx.getRequestId())) {
                                    olderEnteredPlan.countDown();
                                    releaseOlderPlan.await(3, TimeUnit.SECONDS);
                                }
                                return inv.callRealMethod();
                            })
                    .when(f.router)
                    .choosePrefill(any(), any());

            try {
                decode.releaseRequest(dOcc);
                assertTrue(
                        olderEnteredPlan.await(2, TimeUnit.SECONDS),
                        "older waiter must wake and enter choosePrefill");

                var rNewer = request(config, "r-newer-latecomer", 500L, 50, null);
                assertTrue(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(rNewer)
                                .get(2, TimeUnit.SECONDS)
                                .isSuccess());
                releaseOlderPlan.countDown();
                awaitCondition(() -> f.decodeWaitersCount() == 1);
                assertFalse(olderFuture.isDone());
                reportFinished(decode, rNewer);
                assertTrue(olderFuture.get(2, TimeUnit.SECONDS).isSuccess());
            } finally {
                releaseOlderPlan.countDown();
            }
        }
    }

    @Test
    void equalPriorityRequestKeepsItsPendingPlanWhileAnEarlierPlannerRuns() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);
            seedSlowSmoothPrefill(p1);
            var p1Floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();

            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(300L);
            EndpointTestSupport.applyStatus(decode, dStatus).run();

            var olderEnteredPlan = new CountDownLatch(1);
            var releaseOlderPlan = new CountDownLatch(1);
            var pauseOlder = new AtomicBoolean(false);
            doAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if (pauseOlder.get() && "r1-older".equals(ctx.getRequestId())) {
                                    olderEnteredPlan.countDown();
                                    releaseOlderPlan.await(3, TimeUnit.SECONDS);
                                }
                                return inv.callRealMethod();
                            })
                    .when(f.router)
                    .choosePrefill(any(), any());

            try {
                // 1. Older r1 (seq=1, 800 KV) parks on Decode KV headroom (300 KV free).
                var r1 = request(config, "r1-older", 700L, 50, null, 100);
                var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);
                awaitCondition(
                        () ->
                                f.decodeWaitersCount() == 1
                                        && f.scheduler.blockedRequestCount() == 1);

                // 2. Newer r2 (seq=2, 200 KV <= 300 KV) bypasses Decode KV headroom, hits SMOOTH on
                // P1, and queues inside RouteDispatcher(P1).
                var r2 = request(config, "r2-newer-dispatcher", 100L, 50, null, 100);
                var f2 = SchedulerTestServices.entry(f.lifecycle).submit(r2);
                awaitCondition(() -> f.dispatcherSize() == 1 && f.decodeWaitersCount() == 1);

                // Both requests fit individually. The newer request already holds the Prefill
                // assignment on P1.
                pauseOlder.set(true);
                dStatus.setAvailableKvCacheTokens(1_000L);
                EndpointTestSupport.applyStatus(decode, dStatus).run();
                assertTrue(
                        olderEnteredPlan.await(2, TimeUnit.SECONDS),
                        "older r1 must wake and enter choosePrefill");

                p1.releaseRequest(p1Floor);
                assertTrue(f2.get(2, TimeUnit.SECONDS).isSuccess());
                releaseOlderPlan.countDown();
                awaitCondition(() -> f.decodeWaitersCount() == 1);
                assertFalse(f1.isDone());
                reportFinished(decode, r2);
                reportFinished(p1, r2);
                assertTrue(f1.get(2, TimeUnit.SECONDS).isSuccess());
            } finally {
                releaseOlderPlan.countDown();
                p1.releaseRequest(p1Floor);
            }
        }
    }

    @Test
    void unscopedRequestBlockedWhenAllDecodeGroupsFullMustWakeImmediatelyWhenOtherGroupReleases()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f =
                new Fixture(
                        config,
                        2,
                        2,
                        List.of("groupA", "groupB"),
                        List.of("groupA", "groupB"),
                        false)) {
            var dA = f.decodes.get(0);
            var dB = f.decodes.get(1);
            var occA =
                    dA.tryRegisterSelection("occ-a", dA.selectionSnapshot(), 10L, 10L, 50).value();
            var occB =
                    dB.tryRegisterSelection("occ-b", dB.selectionSnapshot(), 10L, 10L, 50).value();

            var r1 = request(config, "r-unscoped-1", 500L, 90, null);
            var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);
            awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);

            var r2 = request(config, "r-unscoped-2", 500L, 50, null);
            var f2 = SchedulerTestServices.entry(f.lifecycle).submit(r2);
            awaitCondition(
                    () -> f.decodeWaitersCount() == 2 && f.scheduler.blockedRequestCount() == 2);
            awaitCondition(() -> r1.telemetry().schedulingDiagnostics() != null);
            var parkedGroup = r1.telemetry().schedulingDiagnostics().get("group");
            DecodeEndpoint toRelease = "groupA".equals(parkedGroup) ? dB : dA;
            DecodeEndpoint.RequestRegistration regToRelease =
                    "groupA".equals(parkedGroup) ? occB : occA;
            toRelease.releaseRequest(regToRelease);

            var resp1 = f1.get(1, TimeUnit.SECONDS);
            assertTrue(
                    resp1.isSuccess(),
                    "unscoped request parked in concrete group="
                            + parkedGroup
                            + " starved when other group released Decode!");
            assertSame(toRelease, r1.committedRoute().decodeEndpoint());
            assertFalse(f2.isDone());
        }
    }

    @Test
    void unboundRequestUsesGroupWithEnoughDecodeKvAfterCapacityUpdate() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);

        try (var f =
                new Fixture(
                        config,
                        2,
                        2,
                        List.of("groupA", "groupB"),
                        List.of("groupA", "groupB"),
                        false)) {
            var pA = f.prefills.get(0);
            var pB = f.prefills.get(1);
            var dA = f.decodes.get(0);
            var dB = f.decodes.get(1);

            var dAStatus = new WorkerStatusResponse();
            dAStatus.setAlive(true);
            dAStatus.setTotalKvCacheTokens(1_000L);
            dAStatus.setAvailableKvCacheTokens(200L);
            EndpointTestSupport.applyStatus(dA, dAStatus).run();

            // Park 3 oversized (800 KV) groupA requests on dA (200 KV free).
            for (int i = 1; i <= 3; i++) {
                SchedulerTestServices.entry(f.lifecycle)
                        .submit(request(config, "rA-large-" + i, 700L, 50, "groupA", 100));
            }
            awaitCondition(
                    () -> f.decodeWaitersCount() == 3 && f.scheduler.blockedRequestCount() == 3);

            // Group A still has less than the 800 tokens each request needs.
            dAStatus.setAvailableKvCacheTokens(250L);
            EndpointTestSupport.applyStatus(dA, dAStatus).run();

            // Prefill cache hits favor A, but only B can admit an 800-token request.
            f.biasCache(pA, 900, pB, 0);
            var rUnscoped = request(config, "r-unscoped-large", 700L, 50, null, 100);
            var unscopedFuture = SchedulerTestServices.entry(f.lifecycle).submit(rUnscoped);

            var resp = unscopedFuture.get(1, TimeUnit.SECONDS);
            assertTrue(resp.isSuccess());
            assertSame(pB, rUnscoped.committedRoute().prefillEndpoint());
            assertSame(dB, rUnscoped.committedRoute().decodeEndpoint());
            long groupAProbes =
                    Mockito.mockingDetails(f.decodeStrategy).getInvocations().stream()
                            .filter(
                                    inv ->
                                            "selectAndRegister".equals(inv.getMethod().getName())
                                                    && inv.getArgument(0) == rUnscoped
                                                    && "groupA".equals(inv.getArgument(1)))
                            .count();
            assertEquals(0L, groupAProbes);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void higherPriorityOvertakesSmoothQueueInPlaceWithoutWithdrawingLowPriorityAssignment(
            boolean anotherRequestAlreadyDispatched) throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);
        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var prefill = f.prefills.getFirst();
            var decode = f.decodes.getFirst();
            seedSlowSmoothPrefill(prefill);
            var floor =
                    prefill.tryRegisterSelection("floor", prefill.selectionSnapshot(), 2_000L, 200L)
                            .value();
            var low = request(config, "low", 2_000L, 10, null);
            var lowResult = SchedulerTestServices.entry(f.lifecycle).submit(low);
            awaitCondition(() -> f.dispatcherSize() == 1 && f.executingCount() == 0);
            long placement = low.getPlacementSequence();
            var running =
                    anotherRequestAlreadyDispatched
                            ? decode.tryRegisterSelection(
                                            "running", decode.selectionSnapshot(), 10, 10, 50)
                                    .value()
                            : null;
            var high = request(config, "high", 2_000L, 90, null);
            var highResult = SchedulerTestServices.entry(f.lifecycle).submit(high);
            if (running != null) {
                // While running holds 1/1 real Decode capacity, high parks on DECODE while low
                // remains untouched in RouteDispatcher(P1).
                awaitCondition(
                        () ->
                                f.decodeWaitersCount() == 1
                                        && f.dispatcherSize() == 1
                                        && f.executingCount() == 0);
                assertFalse(highResult.isDone());
                decode.releaseRequest(running);
            }
            // High joins P1's WorkerQueue ahead of low without withdrawing low back to main queue.
            awaitCondition(() -> f.dispatcherSize() == 2 && f.executingCount() == 0);
            assertEquals(placement, low.getPlacementSequence());
            prefill.releaseRequest(floor);
            assertTrue(highResult.get(2, TimeUnit.SECONDS).isSuccess());
            assertFalse(lowResult.isDone());
            assertSame(decode, high.committedRoute().decodeEndpoint());
            reportFinished(decode, high);
            reportFinished(prefill, high);
            assertTrue(lowResult.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(placement, low.getPlacementSequence());
        }
    }

    @Test
    void oneReleasedDecodeSlotAdmitsOnePendingPlanWhenPrefillIsPaced() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(16);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(16);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);
            seedSlowSmoothPrefill(p1);
            var p1Floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();
            var dOcc =
                    decode.tryRegisterSelection("d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();
            try {
                // Park 8 requests on Decode backpressure while P1 is SMOOTH-paced (budget == 0).
                for (int i = 1; i <= 8; i++) {
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "r-smooth-storm-" + i, 1_000L, 50, null));
                }
                awaitCondition(
                        () ->
                                f.decodeWaitersCount() == 8
                                        && f.scheduler.blockedRequestCount() == 8);

                decode.releaseRequest(dOcc);
                awaitCondition(() -> f.dispatcherSize() == 1 && f.decodeWaitersCount() == 7);
                assertEquals(0L, decode.selectionSnapshot().usage().occupiedRequests());
            } finally {
                p1.releaseRequest(p1Floor);
            }
        }
    }

    @Test
    void higherPriorityDirectlyAttemptsPreemptionWithoutWithdrawingLowPrioritySmoothWaiter()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var prefill = f.prefills.getFirst();
            var decode = f.decodes.getFirst();
            seedSlowSmoothPrefill(prefill);
            var floor =
                    prefill.tryRegisterSelection("floor", prefill.selectionSnapshot(), 2_000L, 200L)
                            .value();
            try {
                var low = request(config, "low", 2_000L, 10, null);
                SchedulerTestServices.entry(f.lifecycle).submit(low);
                awaitCondition(() -> f.dispatcherSize() == 1 && f.executingCount() == 0);

                decode.tryRegisterSelection("running", decode.selectionSnapshot(), 10, 10, 50);

                var high = request(config, "high", 2_000L, 90, null);
                SchedulerTestServices.entry(f.lifecycle).submit(high);
                awaitCondition(
                        () ->
                                f.dispatcherSize() == 1
                                        && f.decodeWaitersCount() == 1
                                        && f.executingCount() == 0);
                org.mockito.Mockito.verify(f.preemption)
                        .start(
                                org.mockito.ArgumentMatchers.argThat(
                                        attempt -> attempt.requestContext() == high),
                                org.mockito.ArgumentMatchers.same(decode),
                                any());
            } finally {
                prefill.releaseRequest(floor);
            }
        }
    }

    @Test
    void lowerPriorityPrefillPlanWaitsWhenHigherPriorityPlanRequeuesInPlaceOnDecode()
            throws Exception {
        assertLowerPriorityWaitsOnDecode(-1L);
    }

    @Test
    void expiredPrefillAssignmentMustKeepHigherPriorityWhileReturningToMainQueue()
            throws Exception {
        assertLowerPriorityWaitsOnDecode(2_000L);
    }

    @Test
    void lowerPriorityRequestDoesNotPolluteRouteDispatcherWhenHigherPriorityDecodeWaiterExists()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var prefill = f.prefills.getFirst();
            var decode = f.decodes.getFirst();
            var status = new WorkerStatusResponse();
            status.setAlive(true);
            status.setTotalKvCacheTokens(1_000L);
            status.setAvailableKvCacheTokens(300L);
            EndpointTestSupport.applyStatus(decode, status).run();

            var high = request(config, "high-800", 700L, 90, null, 100);
            var highResponse = SchedulerTestServices.entry(f.lifecycle).submit(high);
            awaitCondition(() -> f.decodeWaitersCount() == 1 && f.executingCount() == 0);

            var low = request(config, "low-200", 150L, 10, null, 50);
            var lowResponse = SchedulerTestServices.entry(f.lifecycle).submit(low);
            awaitCondition(() -> f.decodeWaitersCount() == 2 && f.executingCount() == 0);

            assertEquals(0, f.dispatcherSize());
            assertEquals(0L, prefill.plannedComputeTokens());
            assertFalse(lowResponse.isDone());
            assertFalse(highResponse.isDone());
        }
    }

    @Test
    void lowerPriorityWaitsInPlaceOnPrefillWhenSoleDecodeIsProtectedAndResumesWhenWaitClears()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        var preemptionConfig = new PreemptionConfig();
        preemptionConfig.setAllowedPreemptionStages(Set.of(PreemptionStage.DECODE_ENGINE_OWNED));
        preemptionConfig.setTimeoutMs(5_000L);
        config.queueScheduler().getOrdering().getPriority().setPreemption(preemptionConfig);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(2L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setMaxWaitingRequests(1);

        try (var f = new Fixture(config, 1, 1, null, null, true)) {
            var prefill = f.prefills.getFirst();
            var decode = f.decodes.getFirst();

            var running = request(config, "r-running-20", 100L, 20, null);
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(running)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            reportFinished(prefill, running);
            var decodeRunning = new WorkerStatusResponse();
            decodeRunning.setAlive(true);
            decodeRunning.setTotalKvCacheTokens(100_000L);
            decodeRunning.setAvailableKvCacheTokens(99_000L);
            decodeRunning.setRunningQueryLen(1);
            decodeRunning.setRunningTaskInfo(
                    Map.of(
                            "r-running-20",
                            runningTask("r-running-20", 100L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(decode, decodeRunning).run();

            var hold =
                    prefill.tryRegisterSelection("hold-p1", prefill.selectionSnapshot(), 100L, 10L)
                            .value();
            assertNotNull(hold);
            try {
                // Queue low(prio=10) onto prefill while prefill is paced.
                var low = request(config, "r-low-10", 100L, 10, null);
                var lowFuture = SchedulerTestServices.entry(f.lifecycle).submit(low);
                awaitCondition(() -> f.dispatcherSize() == 1 && f.executingCount() == 0);

                // Protect the sole Decode with an active higher-priority preemption ResourceWait.
                var wait =
                        decode.createResourceWait(
                                () -> "r-high-preempt",
                                1L,
                                90,
                                System.currentTimeMillis() + 5_000L,
                                100L,
                                100L);
                assertTrue(decode.registerResourceWait(wait));
                try {
                    Mockito.clearInvocations(f.router);
                    assertTrue(prefill.releaseRequest(hold));
                    awaitCondition(
                            () -> {
                                var diag = low.telemetry().schedulingDiagnostics();
                                return diag != null
                                        && "DECODE".equals(diag.get("role"))
                                        && f.dispatcherSize() == 0
                                        && f.orderedQueueSize() == 1
                                        && f.executingCount() == 0;
                            });
                    assertEquals(0L, prefill.plannedComputeTokens());
                    assertFalse(lowFuture.isDone());
                } finally {
                    decode.removeResourceWait(wait);
                }
                // Removing ResourceWait fires CapacityNotifier -> wakes low from orderedQueue!
                assertTrue(lowFuture.get(2, TimeUnit.SECONDS).isSuccess());
                assertSame(prefill, low.committedRoute().prefillEndpoint());
            } finally {
                prefill.releaseRequest(hold);
            }
        }
    }

    @Test
    void successfulPlanDispatchDoesNotSpuriouslyWakeBlockedDecodeWaiters() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(8L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var decode = f.decodes.getFirst();
            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(400L);
            EndpointTestSupport.applyStatus(decode, dStatus).run();

            var large = request(config, "r-large-wait", 700L, 50, null, 100);
            var largeFuture = SchedulerTestServices.entry(f.lifecycle).submit(large);
            awaitCondition(() -> f.decodeWaitersCount() == 1);

            Mockito.clearInvocations(f.router);
            var small = request(config, "r-small-pass", 100L, 50, null, 100);
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(small)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            Thread.sleep(60L);

            long largeReplans =
                    Mockito.mockingDetails(f.router).getInvocations().stream()
                            .filter(
                                    inv ->
                                            "choosePrefill".equals(inv.getMethod().getName())
                                                    && inv.getArgument(0) == large)
                            .count();
            assertEquals(
                    0L,
                    largeReplans,
                    "successful dispatch consuming Decode capacity must not wake blocked Decode"
                            + " waiters");
            assertFalse(largeFuture.isDone());
        }
    }

    @Test
    void lockFreeRequestStageReadersMustObserveVolatileOrSynchronizedState() throws Exception {
        var phaseMethod = RequestContext.class.getMethod("phase");
        var isCancelledMethod = RequestContext.class.getMethod("isCancelled");
        var isOpenMethod = RequestContext.class.getDeclaredMethod("isOpenForPlanning");
        boolean allReadersSynchronized =
                Modifier.isSynchronized(phaseMethod.getModifiers())
                        && Modifier.isSynchronized(isCancelledMethod.getModifiers())
                        && Modifier.isSynchronized(isOpenMethod.getModifiers());
        if (allReadersSynchronized) return;

        Class<?> pendingClass = Class.forName("org.flexlb.balance.schedule.RequestContext$Pending");
        Class<?> activeClass =
                Class.forName("org.flexlb.balance.schedule.RouteExecutionTracker$ActiveExecution");
        var pendingEndState = pendingClass.getDeclaredField("pendingEndState");
        var cancelDuringSelection = pendingClass.getDeclaredField("cancelDuringSelection");
        var activeEndState = activeClass.getDeclaredField("endState");
        var activeCancelReason = activeClass.getDeclaredField("cancellationReason");

        assertTrue(
                Modifier.isVolatile(pendingEndState.getModifiers()),
                "RequestContext.Pending.pendingEndState is read lock-free without volatile");
        assertTrue(
                Modifier.isVolatile(cancelDuringSelection.getModifiers()),
                "RequestContext.Pending.cancelDuringSelection is read lock-free without volatile");
        assertTrue(
                Modifier.isVolatile(activeEndState.getModifiers()),
                "RouteExecutionTracker.ActiveExecution.endState is read lock-free without volatile");
        assertTrue(
                Modifier.isVolatile(activeCancelReason.getModifiers()),
                "RouteExecutionTracker.ActiveExecution.cancellationReason is read lock-free without"
                        + " volatile");
    }

    @Test
    void concurrentPlanDuringDecodeCommitMustNotDoubleCountOrStarveSecondSlot() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(2L);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var r1Registered = new CountDownLatch(1);
            var releaseR1 = new CountDownLatch(1);
            doAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                var res = inv.callRealMethod();
                                if ("r1-commit-window".equals(ctx.getRequestId())) {
                                    r1Registered.countDown();
                                    releaseR1.await(3, TimeUnit.SECONDS);
                                }
                                return res;
                            })
                    .when(f.router)
                    .selectAndRegister(
                            any(),
                            any(),
                            any(
                                    org.flexlb.balance.strategy.PrefillSelectionStrategy.Assignment
                                            .class));

            try {
                var r1 = request(config, "r1-commit-window", 500L, 50, null);
                var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);
                assertTrue(
                        r1Registered.await(2, TimeUnit.SECONDS),
                        "r1 must finish real Decode registration");

                // While r1 has real Decode reservation (1/2) and has not yet exited runTask,
                // r2 must NOT see double-counted 2/2 and starve in waitingForCapacity(DECODE).
                var r2 = request(config, "r2-second-slot", 500L, 50, null);
                var f2 = SchedulerTestServices.entry(f.lifecycle).submit(r2);
                Thread.sleep(80L);
                releaseR1.countDown();

                assertTrue(f1.get(1, TimeUnit.SECONDS).isSuccess());
                assertTrue(
                        f2.get(1, TimeUnit.SECONDS).isSuccess(),
                        "r2 must take the second Decode slot without starving until periodic"
                                + " check");
            } finally {
                releaseR1.countDown();
            }
        }
    }

    @Test
    void otherGroupPrefillReleaseAndNoOpDecodeHeartbeatsMustNotWakeBlockedWaiters()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(null);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);

        try (var f =
                new Fixture(
                        config,
                        2,
                        2,
                        List.of("groupA", "groupB"),
                        List.of("groupA", "groupB"),
                        false)) {
            var pB = f.prefills.get(1);
            var dB = f.decodes.get(1);

            // Part A: groupA has 0 healthy Prefills -> park 4 groupA requests on PREFILL.
            when(f.registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null))
                    .thenReturn(List.of(pB));
            for (int i = 1; i <= 4; i++) {
                SchedulerTestServices.entry(f.lifecycle)
                        .submit(request(config, "rA-no-prefill-" + i, 500L, 50, "groupA"));
            }
            awaitCondition(() -> f.scheduler.blockedRequestCount() == 4);

            Mockito.clearInvocations(f.router);
            for (int i = 1; i <= 4; i++) {
                var rB = request(config, "rB-healthy-" + i, 500L, 50, "groupB");
                assertTrue(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(rB)
                                .get(2, TimeUnit.SECONDS)
                                .isSuccess());
                reportFinished(pB, rB);
                reportFinished(dB, rB);
            }
            Thread.sleep(80L);
            long groupAReplans =
                    Mockito.mockingDetails(f.router).getInvocations().stream()
                            .filter(
                                    inv ->
                                            "choosePrefill".equals(inv.getMethod().getName())
                                                    && "groupA".equals(inv.getArgument(1)))
                            .count();
            assertEquals(
                    0L,
                    groupAReplans,
                    "groupB Prefill releases must not wake pinned groupA Prefill waiters");

            // Part B: groupB Decode has 200 KV free -> park 3 oversized (800 KV) groupB requests.
            var dBStatus = new WorkerStatusResponse();
            dBStatus.setAlive(true);
            dBStatus.setTotalKvCacheTokens(1_000L);
            dBStatus.setAvailableKvCacheTokens(200L);
            EndpointTestSupport.applyStatus(dB, dBStatus).run();
            for (int i = 1; i <= 3; i++) {
                SchedulerTestServices.entry(f.lifecycle)
                        .submit(request(config, "rB-large-" + i, 700L, 50, "groupB", 100));
            }
            awaitCondition(() -> f.scheduler.blockedRequestCount() == 7);

            Mockito.clearInvocations(f.router);
            for (int i = 0; i < 5; i++) {
                EndpointTestSupport.applyStatus(dB, dBStatus).run();
            }
            Thread.sleep(80L);
            long decodeHeartbeatReplans =
                    Mockito.mockingDetails(f.router).getInvocations().stream()
                            .filter(
                                    inv ->
                                            "choosePrefill".equals(inv.getMethod().getName())
                                                    && "groupB".equals(inv.getArgument(1)))
                            .count();
            assertEquals(
                    0L,
                    decodeHeartbeatReplans,
                    "unchanged Decode status heartbeats must not wake blocked Decode waiters");
        }
    }

    @Test
    void highPriorityDirectlyPreemptsRunningRequestWithoutWithdrawingSmoothQueuedLowPriority()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        var preemptionConfig = new PreemptionConfig();
        preemptionConfig.setAllowedPreemptionStages(Set.of(PreemptionStage.DECODE_ENGINE_OWNED));
        preemptionConfig.setTimeoutMs(5_000L);
        config.queueScheduler().getOrdering().getPriority().setPreemption(preemptionConfig);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);

        try (var f = new Fixture(config, 2, 1, null, null, true)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var decode = f.decodes.getFirst();

            // 1. Pace P1 so lowQueued(prio=20, cache biased to P1) queues in RouteDispatcher(P1).
            seedSlowSmoothPrefill(p1);
            var floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();
            try {
                f.biasCache(p1, 9_500, p2, 0);
                var lowQueued = request(config, "r-low-smooth-queued", 10_000L, 20, null);
                var lowQueuedFuture = SchedulerTestServices.entry(f.lifecycle).submit(lowQueued);
                awaitCondition(() -> f.dispatcherSize() == 1 && f.executingCount() == 0);

                // 2. Dispatch running(prio=20, biased to idle P2) to occupy the sole real Decode
                // slot (1/1) in RUNNING state.
                f.biasCache(p1, 0, p2, 9_500);
                var running = request(config, "r-low-running", 100L, 20, null);
                assertTrue(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(running)
                                .get(2, TimeUnit.SECONDS)
                                .isSuccess());
                reportFinished(p2, running);
                var decodeRunning = new WorkerStatusResponse();
                decodeRunning.setAlive(true);
                decodeRunning.setTotalKvCacheTokens(100_000L);
                decodeRunning.setAvailableKvCacheTokens(99_000L);
                decodeRunning.setRunningQueryLen(1);
                decodeRunning.setRunningTaskInfo(
                        Map.of(
                                "r-low-running",
                                runningTask("r-low-running", 100L, 0L, TaskPhase.RUNNING, 10L)));
                EndpointTestSupport.applyStatus(decode, decodeRunning).run();

                // 3. Submit high(prio=90): real Decode is 1/1 full -> triggers direct preemption
                // of running without withdrawing lowQueued from RouteDispatcher(P1).
                var high = request(config, "r-high-preempt", 100L, 90, null);
                var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(high);
                awaitCondition(
                        () -> running.cancellationReason() == CancelReason.PRIORITY_PREEMPTED,
                        1_500L);
                assertEquals(
                        1,
                        f.dispatcherSize(),
                        "low-priority SMOOTH waiter must not be withdrawn during high-priority"
                                + " preemption");

                var cancelled = finishedTask("r-low-running", 100L, 0L, 20L);
                cancelled.setErrorCode(StrategyErrorType.PRIORITY_PREEMPTED.getErrorCode());
                cancelled.setPriorityPreemptionProgress(
                        org.flexlb.worker.status.PriorityPreemptionProgress.CANCELED);
                var decodeFreed = new WorkerStatusResponse();
                decodeFreed.setAlive(true);
                decodeFreed.setTotalKvCacheTokens(100_000L);
                decodeFreed.setAvailableKvCacheTokens(100_000L);
                decodeFreed.setFinishedTaskInfo(Map.of("r-low-running", cancelled));
                EndpointTestSupport.applyStatus(decode, decodeFreed).run();

                assertTrue(highFuture.get(2, TimeUnit.SECONDS).isSuccess());
                assertEquals(1, f.dispatcherSize());
                assertFalse(lowQueuedFuture.isDone());

                // 4. Finish high and open P1 SMOOTH pacing -> lowQueued resumes in-place on P1.
                reportFinished(decode, high);
                reportFinished(high.committedRoute().prefillEndpoint(), high);
                p1.releaseRequest(floor);
                assertTrue(lowQueuedFuture.get(2, TimeUnit.SECONDS).isSuccess());
                assertSame(p1, lowQueued.committedRoute().prefillEndpoint());
            } finally {
                p1.releaseRequest(floor);
            }
        }
    }

    @Test
    void highPriorityRequestInMainQueueBlocksLowerPriorityDispatchWhenStage1BatchIsFull()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.queueScheduler().getPrefillDispatch().setDecisionBatchSize(1);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var p1 = f.prefills.getFirst();
            seedSlowSmoothPrefill(p1);
            var floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();

            var midEntered = new CountDownLatch(1);
            var releaseMid = new CountDownLatch(1);
            doAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if ("r-mid-50".equals(ctx.getRequestId())) {
                                    midEntered.countDown();
                                    releaseMid.await(3, TimeUnit.SECONDS);
                                }
                                return inv.callRealMethod();
                            })
                    .when(f.router)
                    .choosePrefill(any(), any());

            try {
                // 1. Queue r60(prio=60) in RouteDispatcher(P1) holding planned Decode slot 1/1.
                var r60 = request(config, "r-queued-60", 2_000L, 60, null);
                var f60 = SchedulerTestServices.entry(f.lifecycle).submit(r60);
                awaitCondition(() -> f.dispatcherSize() == 1);

                // 2. Occupy the sole decisionBatchSize=1 slot with rMid(prio=50).
                var rMid = request(config, "r-mid-50", 2_000L, 50, null);
                SchedulerTestServices.entry(f.lifecycle).submit(rMid);
                assertTrue(midEntered.await(2, TimeUnit.SECONDS));

                // 3. Submit rHigh(prio=90) -> waits in orderedQueue while Stage-1 batch is full.
                var rHigh = request(config, "r-high-90", 2_000L, 90, null);
                var fHigh = SchedulerTestServices.entry(f.lifecycle).submit(rHigh);
                awaitCondition(() -> f.scheduler.queuedRequestCount() >= 3);

                // 4. Open P1's SMOOTH budget: r60(prio=60) must NOT dispatch while rHigh(prio=90)
                // is waiting in orderedQueue!
                p1.releaseRequest(floor);
                Thread.sleep(80L);
                assertFalse(
                        f60.isDone(),
                        "r60(prio=60) in RouteDispatcher must not steal Decode from rHigh(prio=90)"
                                + " waiting in orderedQueue when Stage-1 batch is full");

                releaseMid.countDown();
                assertTrue(fHigh.get(2, TimeUnit.SECONDS).isSuccess());
                assertFalse(f60.isDone());
            } finally {
                releaseMid.countDown();
                p1.releaseRequest(floor);
            }
        }
    }

    @Test
    void singleDecodeSlotReleaseWakesOnlyOneOfManyWaiters() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(32);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(2L);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var decode = f.decodes.getFirst();
            var occ1 =
                    decode.tryRegisterSelection("d-occ-1", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();
            var occ2 =
                    decode.tryRegisterSelection("d-occ-2", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();
            var futures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 1; i <= 16; i++) {
                futures.add(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(request(config, "r-herd-" + i, 500L, 50, null)));
            }
            awaitCondition(() -> f.decodeWaitersCount() == 16);

            Mockito.clearInvocations(f.router);
            decode.releaseRequest(occ1);
            assertTrue(futures.getFirst().get(2, TimeUnit.SECONDS).isSuccess());
            Thread.sleep(80L);

            long planProbes =
                    Mockito.mockingDetails(f.router).getInvocations().stream()
                            .filter(inv -> "choosePrefill".equals(inv.getMethod().getName()))
                            .count();
            assertTrue(
                    planProbes <= 2L,
                    "releasing 1 Decode slot must probe at most 1 admitted waiter + 1 closing probe"
                            + " instead of waking all 16, observed="
                            + planProbes);
            assertEquals(15, f.decodeWaitersCount());
            decode.releaseRequest(occ2);
        }
    }

    @Test
    void fullGroupDecodeSaturationHoldsRequestInPlaceOnPrefillZeroSpinAndWakesWithAffinity()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);

        try (var f = new Fixture(config, 2, 1, null, null, false)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var decode = f.decodes.getFirst();
            seedSlowSmoothPrefill(p1);
            var floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();
            try {
                // Assign r1 onto P1 while Decode is open, paced inside RouteDispatcher(P1).
                f.biasCache(p1, 9_500, p2, 0);
                var r1 = request(config, "r-inplace-p1", 10_000L, 50, null);
                var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);
                awaitCondition(() -> f.dispatcherSize() == 1 && f.executingCount() == 0);
                long originalSeq = r1.getPlacementSequence();

                // Saturate the sole Decode slot and switch cache bias to P2; then open P1 SMOOTH.
                var dOcc =
                        decode.tryRegisterSelection(
                                        "d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                                .value();
                f.biasCache(p1, 0, p2, 9_500);
                Mockito.clearInvocations(f.router);
                p1.releaseRequest(floor);

                // r1 hits full Decode -> releases P1 PlannedLoad, preserves original sequence, and
                // parks cleanly in OrderedRequestQueue with zero spin.
                awaitCondition(
                        () -> {
                            var diag = r1.telemetry().schedulingDiagnostics();
                            return diag != null
                                    && "DECODE".equals(diag.get("role"))
                                    && f.dispatcherSize() == 0
                                    && f.orderedQueueSize() == 1
                                    && f.executingCount() == 0;
                        });
                assertEquals(
                        0L,
                        p1.plannedComputeTokens(),
                        "Stage-2 Decode block must immediately release stale Prefill PlannedLoad");
                Thread.sleep(80L);
                long dispatchAttemptsWhileBlocked =
                        Mockito.mockingDetails(f.router).getInvocations().stream()
                                .filter(
                                        inv ->
                                                "selectAndRegister"
                                                        .equals(inv.getMethod().getName()))
                                .count();
                assertEquals(
                        1L,
                        dispatchAttemptsWhileBlocked,
                        "parked Decode waiter must pause with zero spin");

                // Release Decode -> r1 wakes preserving original placementSequence and re-runs
                // choosePrefill to pick the newly optimal P2!
                decode.releaseRequest(dOcc);
                assertTrue(f1.get(2, TimeUnit.SECONDS).isSuccess());
                assertSame(p2, r1.committedRoute().prefillEndpoint());
                assertEquals(originalSeq, r1.getPlacementSequence());
            } finally {
                p1.releaseRequest(floor);
            }
        }
    }

    @Test
    void
            crossPriorityDecodeBarrierBlocksLowerPriorityOnOtherPrefillWhileSamePrioritySmallKvBypasses()
                    throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(8L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);

        try (var f = new Fixture(config, 2, 1, null, null, false)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var decode = f.decodes.getFirst();
            seedSlowSmoothPrefill(p1);
            seedSlowSmoothPrefill(p2);
            var floor1 =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 5_000L, 200L)
                            .value();
            var floor2 =
                    p2.tryRegisterSelection("p2-floor", p2.selectionSnapshot(), 5_000L, 200L)
                            .value();

            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(1_000L);
            EndpointTestSupport.applyStatus(decode, dStatus).run();

            try {
                // Queue highLarge(prio=90, 800 KV) on P1 and lowOnP2(prio=20, 100 KV) on P2.
                f.biasCache(p1, 50, p2, 0);
                var highLarge = request(config, "r-high-large", 700L, 90, null, 100);
                var highLargeFuture = SchedulerTestServices.entry(f.lifecycle).submit(highLarge);
                awaitCondition(() -> f.dispatcherSize() == 1 && f.executingCount() == 0);

                f.biasCache(p1, 0, p2, 50);
                var lowOnP2 = request(config, "r-low-p2", 80L, 20, null, 20);
                var lowOnP2Future = SchedulerTestServices.entry(f.lifecycle).submit(lowOnP2);
                awaitCondition(() -> f.dispatcherSize() == 2 && f.executingCount() == 0);

                // Drop Decode KV to 300 -> release floor1 so highLarge blocks on Decode and parks
                // in OrderedRequestQueue; then release floor2 on P2.
                dStatus.setAvailableKvCacheTokens(300L);
                EndpointTestSupport.applyStatus(decode, dStatus).run();
                p1.releaseRequest(floor1);
                awaitCondition(
                        () -> {
                            var diag = highLarge.telemetry().schedulingDiagnostics();
                            return diag != null
                                    && "DECODE".equals(diag.get("role"))
                                    && f.orderedQueueSize() == 1
                                    && f.dispatcherSize() == 1
                                    && f.executingCount() == 0;
                        });
                p2.releaseRequest(floor2);

                // lowOnP2(prio=20) on P2 MUST remain blocked behind highLarge(prio=90)!
                assertNull(
                        lowOnP2Future
                                .copy()
                                .completeOnTimeout(null, 200, TimeUnit.MILLISECONDS)
                                .get(),
                        "low-priority entry on P2 must be blocked by high-priority Decode waiter"
                                + " in OrderedRequestQueue");

                // New lowMain(prio=20) MUST park in orderedQueue and NOT enter RouteDispatcher.
                var lowMain = request(config, "r-low-main", 80L, 20, null, 20);
                var lowMainFuture = SchedulerTestServices.entry(f.lifecycle).submit(lowMain);
                awaitCondition(
                        () ->
                                f.orderedQueueSize() == 2
                                        && f.dispatcherSize() == 1
                                        && f.executingCount() == 0);
                assertFalse(lowMainFuture.isDone());

                // Same-priority highSmall(prio=90, 100 KV <= 300 KV) MUST bypass highLarge
                // (work-conserving)!
                f.biasCache(p1, 9_500, p2, 0);
                var highSmall = request(config, "r-high-small", 80L, 90, null, 20);
                assertTrue(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(highSmall)
                                .get(2, TimeUnit.SECONDS)
                                .isSuccess());
                assertFalse(lowOnP2Future.isDone());
                assertFalse(highLargeFuture.isDone());
            } finally {
                p1.releaseRequest(floor1);
                p2.releaseRequest(floor2);
            }
        }
    }

    @Test
    void decodeReleaseGivesSinglePermitToHigherPriorityMainQueueWaiterOverLowerPriorityDispatcher()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var p1 = f.prefills.getFirst();
            var decode = f.decodes.getFirst();
            seedSlowSmoothPrefill(p1);
            var floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();
            try {
                // 1. Place lowInDispatcher(prio=20) into RouteDispatcher(P1), then fill Decode
                // and release floor so lowInDispatcher transitions to parked DECODE waiting.
                var low = request(config, "r-low-disp", 1_000L, 20, null);
                var lowFuture = SchedulerTestServices.entry(f.lifecycle).submit(low);
                awaitCondition(() -> f.dispatcherSize() == 1 && f.executingCount() == 0);

                var dOcc =
                        decode.tryRegisterSelection(
                                        "d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                                .value();
                p1.releaseRequest(floor);
                awaitCondition(
                        () -> {
                            var diag = low.telemetry().schedulingDiagnostics();
                            return diag != null
                                    && "DECODE".equals(diag.get("role"))
                                    && f.dispatcherSize() == 0
                                    && f.orderedQueueSize() == 1
                                    && f.executingCount() == 0;
                        });

                // 2. Submit highInMain(prio=90) while Decode is 1/1 full -> parks in orderedQueue.
                var high = request(config, "r-high-main", 1_000L, 90, null);
                var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(high);
                awaitCondition(
                        () ->
                                f.orderedQueueSize() == 2
                                        && f.dispatcherSize() == 0
                                        && f.executingCount() == 0);

                // 3. Release the sole Decode slot: 1 permit MUST go to highInMain(90), NOT
                // lowInDispatcher(20)!
                decode.releaseRequest(dOcc);
                assertTrue(highFuture.get(2, TimeUnit.SECONDS).isSuccess());
                assertFalse(lowFuture.isDone());

                // 4. Finish high -> lowInDispatcher wakes in-place and succeeds.
                reportFinished(decode, high);
                reportFinished(p1, high);
                assertTrue(lowFuture.get(2, TimeUnit.SECONDS).isSuccess());
            } finally {
                p1.releaseRequest(floor);
            }
        }
    }

    @Test
    void prefillTransientHardFullAndRetirementReturnToMainQueueAndSelectPeer() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(4L);

        // Part A: transient hard-full (CAPACITY_FULL) on P1 during assigned dispatch immediately
        // returns to main queue preserving placementSequence and picks peer P2.
        try (var f = new Fixture(config, 2, 1, null, null, false)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            f.biasCache(p1, 900, p2, 0);
            var extHolder =
                    new java.util.concurrent.atomic.AtomicReference<
                            PrefillEndpoint.RequestRegistration>();
            var injected = new AtomicBoolean(false);
            doAnswer(
                            inv -> {
                                if (injected.compareAndSet(false, true)) {
                                    extHolder.set(
                                            p1.tryRegisterSelection(
                                                            "ext-p1",
                                                            p1.selectionSnapshot(),
                                                            100L,
                                                            10L)
                                                    .value());
                                }
                                return inv.callRealMethod();
                            })
                    .when(f.router)
                    .selectAndRegister(
                            any(),
                            any(),
                            any(
                                    org.flexlb.balance.strategy.PrefillSelectionStrategy.Assignment
                                            .class));

            var req = request(config, "r-hardfull-fallback", 500L, 50, null);
            var resp =
                    SchedulerTestServices.entry(f.lifecycle).submit(req).get(2, TimeUnit.SECONDS);
            assertTrue(resp.isSuccess());
            assertSame(p2, req.committedRoute().prefillEndpoint());
            assertEquals(1L, req.getPlacementSequence());
            if (extHolder.get() != null) p1.releaseRequest(extHolder.get());
        }

        // Part B: physical retirement of P1 returns queued entry to main queue preserving
        // placementSequence and picks peer P2.
        var smoothConfig = baseConfig();
        smoothConfig.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        smoothConfig.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        smoothConfig.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(4L);
        smoothConfig
                .queueScheduler()
                .getPrefillDispatch()
                .setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        smoothConfig.queueScheduler().getPrefillDispatch().getSmooth().setBatchTokens(10_000L);
        smoothConfig.queueScheduler().getPrefillDispatch().getSmooth().setSafetyFloorRatio(0.2);
        try (var f = new Fixture(smoothConfig, 2, 1, null, null, false)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            seedSlowSmoothPrefill(p1);
            var floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();
            f.biasCache(p1, 9_500, p2, 0);
            var req = request(smoothConfig, "r-retire-fallback", 10_000L, 50, null);
            var future = SchedulerTestServices.entry(f.lifecycle).submit(req);
            awaitCondition(() -> f.dispatcherSize() == 1 && f.executingCount() == 0);
            long seq = req.getPlacementSequence();

            when(f.registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null))
                    .thenReturn(List.of(p2));
            EndpointTestSupport.closeAndWait(p1);

            assertTrue(future.get(2, TimeUnit.SECONDS).isSuccess());
            assertSame(p2, req.committedRoute().prefillEndpoint());
            assertEquals(seq, req.getPlacementSequence());
            assertNotNull(floor);
        }
    }

    @Test
    void awakenedPrefillWaiterReplansByCostAndCanSelectDifferentWorker() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(2);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(8L);

        try (var f = new Fixture(config, 2, 1, null, null, false)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            // Fill both Prefills to hard capacity: p1 has heavy load (2000 + 2000), p2 has light
            // load (100 + 100). Releasing p2 silently (without notifying) and then releasing one
            // slot on p1 must wake the main-queue waiter to re-run planRoute and select cheaper p2.
            var p1Hold1 =
                    p1.tryRegisterSelection("p1-h1", p1.selectionSnapshot(), 2_000L, 200L).value();
            var p1Hold2 =
                    p1.tryRegisterSelection("p1-h2", p1.selectionSnapshot(), 2_000L, 200L).value();
            var p2Hold1 =
                    p2.tryRegisterSelection("p2-h1", p2.selectionSnapshot(), 100L, 20L).value();
            var p2Hold2 =
                    p2.tryRegisterSelection("p2-h2", p2.selectionSnapshot(), 100L, 20L).value();
            try {
                var waiting = request(config, "r-replan", 100L, 50, null);
                var future = SchedulerTestServices.entry(f.lifecycle).submit(waiting);
                awaitCondition(
                        () ->
                                f.parkedWaitersCount() == 1
                                        && f.dispatcherSize() == 0
                                        && f.executingCount() == 0);

                // Free p2 without notification (rollbackSelection does not fire CapacityNotifier),
                // then release one slot on p1 (which fires CapacityNotifier).
                p2.rollbackSelection(p2Hold2);
                p1.releaseRequest(p1Hold2);

                assertTrue(future.get(2, TimeUnit.SECONDS).isSuccess());
                assertSame(
                        p2,
                        waiting.committedRoute().prefillEndpoint(),
                        "awakened Prefill waiter must re-run cost-based selection instead of"
                                + " binding directly to the worker that freed capacity");
            } finally {
                p1.releaseRequest(p1Hold1);
                p1.releaseRequest(p1Hold2);
                p2.releaseRequest(p2Hold1);
                p2.releaseRequest(p2Hold2);
            }
        }
    }

    @Test
    void smoothDispatcherSpreadsQueueAcrossPrefillsUsingPrefillPlannedLoad() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(32);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(16L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);

        try (var f = new Fixture(config, 2, 1, null, null, false)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            seedSlowSmoothPrefill(p1);
            seedSlowSmoothPrefill(p2);
            var floor1 =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();
            var floor2 =
                    p2.tryRegisterSelection("p2-floor", p2.selectionSnapshot(), 2_000L, 200L)
                            .value();
            try {
                for (int i = 1; i <= 8; i++) {
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "r-spread-" + i, 1_000L, 50, null));
                }
                awaitCondition(
                        () ->
                                f.dispatcherSize() == 8
                                        && f.orderedQueueSize() == 0
                                        && f.executingCount() == 0);
                assertTrue(p1.plannedComputeTokens() > 0L);
                assertTrue(p2.plannedComputeTokens() > 0L);
            } finally {
                p1.releaseRequest(floor1);
                p2.releaseRequest(floor2);
            }
        }
    }

    @Test
    void retiredPrefillRestoresPlanBeforePlannerFinishesHandoff() throws Exception {
        var config = smoothHandoffConfig();
        var request = request(config, "retiring-prefill", 1_000L, 50, null);
        var lock = new ObservedSchedulerLock();
        var queued = new CountDownLatch(1);
        var finishHandoff = new CountDownLatch(1);
        try (var f = new Fixture(config, 2, 1, null, null, false, lock)) {
            var first = f.prefills.getFirst();
            var spare = f.prefills.getLast();
            when(f.registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null))
                    .thenReturn(List.of(first));
            seedSlowSmoothPrefill(first);
            first.tryRegisterSelection("floor", first.selectionSnapshot(), 2_000L, 200L);
            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(f.scheduler, "dispatcher");
            var armed = new AtomicBoolean(true);
            // Freeze the first planner after its candidate becomes visible to other threads.
            lock.observe(
                    () -> dispatcher.contains(request) && armed.compareAndSet(true, false),
                    () -> {
                        queued.countDown();
                        awaitRelease(finishHandoff);
                    });
            var result = SchedulerTestServices.entry(f.lifecycle).submit(request);
            try {
                assertTrue(queued.await(2, TimeUnit.SECONDS));
                when(f.registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null))
                        .thenReturn(List.of(spare));
                EndpointTestSupport.closeAsync(first)
                        .toCompletableFuture()
                        .get(2, TimeUnit.SECONDS);
            } finally {
                finishHandoff.countDown();
            }
            var response = result.copy().completeOnTimeout(null, 2, TimeUnit.SECONDS).get();
            assertNotNull(
                    response, "the request was not rescheduled onto the available spare Prefill");
            assertTrue(response.isSuccess());
            assertSame(spare, request.committedRoute().prefillEndpoint());
            verify(f.router)
                    .selectAndRegister(
                            same(request),
                            any(),
                            any(
                                    org.flexlb.balance.strategy.PrefillSelectionStrategy.Assignment
                                            .class));
        }
    }

    @Test
    void immediateDispatchYieldsToHigherPriorityRequestWaitingForPlanner() throws Exception {
        var config = baseConfig();
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.queueScheduler().getPrefillDispatch().setDecisionBatchSize(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var low = request(config, "already-planning", 10L, 10, null);
            var high = request(config, "waiting-for-planner", 10L, 90, null);
            var started = new CountDownLatch(1);
            var release = new CountDownLatch(1);
            pausePlanning(f, low, started, release);
            var lowResult = SchedulerTestServices.entry(f.lifecycle).submit(low);
            CompletableFuture<Response> highResult;
            try {
                assertTrue(started.await(2, TimeUnit.SECONDS));
                highResult = SchedulerTestServices.entry(f.lifecycle).submit(high);
            } finally {
                release.countDown();
            }
            awaitCondition(() -> highResult.isDone() || lowResult.isDone());
            assertTrue(
                    highResult.isDone(),
                    "the waiting high-priority request owns the only Decode slot");
            assertTrue(highResult.get().isSuccess());
            assertFalse(lowResult.isDone());
        }
    }

    @Test
    void expiredSmoothWakeupSleepsWhileAllPlannersAreBusy() throws Exception {
        var config = smoothHandoffConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        ReflectionTestUtils.setField(config.getInternalRuntime(), "queuePlannerThreads", 1);
        var lock = new ObservedSchedulerLock();
        try (var f = new Fixture(config, 1, 1, null, null, false, lock)) {
            var prefill = f.prefills.getFirst();
            seedSlowSmoothPrefill(prefill);
            prefill.tryRegisterSelection("floor", prefill.selectionSnapshot(), 2_000L, 200L);
            var queuedResult =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "smooth-timed", 2_000L, 50, null));
            awaitCondition(() -> f.dispatcherSize() == 1 && f.executingCount() == 0);

            var blocker = request(config, "occupies-planner", 500L, 50, null);
            var started = new CountDownLatch(1);
            var release = new CountDownLatch(1);
            pausePlanning(f, blocker, started, release);
            SchedulerTestServices.entry(f.lifecycle).submit(blocker);
            try {
                assertTrue(started.await(2, TimeUnit.SECONDS));
                var dispatcher =
                        (RouteDispatcher) ReflectionTestUtils.getField(f.scheduler, "dispatcher");
                long due = dispatcher.earliestWakeupNanos(Long.MAX_VALUE);
                assertTrue(
                        due != Long.MAX_VALUE, "the SMOOTH candidate must have a scheduled wakeup");
                var schedulerThread =
                        (Thread) ReflectionTestUtils.getField(f.scheduler, "schedulerThread");
                var repeatedPolls = new CountDownLatch(32);
                lock.observe(
                        () ->
                                Thread.currentThread() == schedulerThread
                                        && System.nanoTime() - due >= 0,
                        repeatedPolls::countDown);
                long observationNanos =
                        Math.max(0L, due - System.nanoTime()) + TimeUnit.MILLISECONDS.toNanos(300);
                assertFalse(
                        repeatedPolls.await(observationNanos, TimeUnit.NANOSECONDS),
                        "the scheduling thread repeatedly polled an expired deadline with no free planner");
                assertFalse(queuedResult.isDone());
            } finally {
                release.countDown();
            }
            assertTrue(
                    queuedResult.get(2, TimeUnit.SECONDS).isSuccess(),
                    "a free planner must resume the expired SMOOTH candidate");
        }
    }

    private static FlexlbConfig smoothHandoffConfig() {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(128);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(64L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);
        return config;
    }

    private static FlexlbConfig baseConfig() {
        var config = SchedulingTestConfig.newConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(25L);
        return config;
    }

    private static void pausePlanning(
            Fixture f, RequestContext request, CountDownLatch started, CountDownLatch release) {
        doAnswer(
                        invocation -> {
                            started.countDown();
                            awaitRelease(release);
                            return invocation.callRealMethod();
                        })
                .when(f.router)
                .choosePrefill(same(request), any());
    }

    private static void awaitRelease(CountDownLatch release) {
        try {
            assertTrue(release.await(8, TimeUnit.SECONDS), "test did not release the planner");
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new AssertionError(interrupted);
        }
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

    private static void assertLowerPriorityWaitsOnDecode(long assignmentTtlMs) throws Exception {
        var config = baseConfig();
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        // Dispatch one assignment at a time so the second request cannot already be in flight.
        ReflectionTestUtils.setField(config.getInternalRuntime(), "queuePlannerThreads", 1);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setAssignmentTtlMs(assignmentTtlMs);
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setMaxWaitingRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);

        try (var f = new Fixture(config, 1, 1, null, null, false)) {
            var prefill = f.prefills.getFirst();
            var decode = f.decodes.getFirst();
            var status = new WorkerStatusResponse();
            status.setAlive(true);
            status.setTotalKvCacheTokens(1_000L);
            status.setAvailableKvCacheTokens(1_000L);
            EndpointTestSupport.applyStatus(decode, status).run();
            var pending =
                    prefill.tryRegisterSelection(
                                    "hold-prefill", prefill.selectionSnapshot(), 1L, 1L)
                            .value();
            assertNotNull(pending);

            var high = request(config, "high-needs-800", 700L, 90, null, 100);
            var low = request(config, "low-needs-100", 80L, 10, null, 20);
            var highResponse = SchedulerTestServices.entry(f.lifecycle).submit(high);
            if (assignmentTtlMs > 0) {
                // Give the lower-priority assignment a later expiry. Both requests still wait
                // behind the occupied Prefill slot until the Decode capacity report below.
                awaitCondition(() -> f.dispatcherSize() == 1 && f.executingCount() == 0);
                TimeUnit.MILLISECONDS.sleep(assignmentTtlMs / 2);
            }
            var lowResponse = SchedulerTestServices.entry(f.lifecycle).submit(low);
            awaitCondition(() -> f.dispatcherSize() == 2 && f.executingCount() == 0);

            // Both assignments exist before this report. Only the smaller request now fits Decode.
            status.setAvailableKvCacheTokens(200L);
            EndpointTestSupport.applyStatus(decode, status).run();
            if (assignmentTtlMs > 0) {
                // Keep pending Prefill held so high expires via assignmentTtlMs inside
                // RouteDispatcher, returns to OrderedRequestQueue, and still blocks low.
                verify(f.router, Mockito.timeout(5_000).atLeast(2))
                        .choosePrefill(same(high), any());
                assertTrue(prefill.releaseRequest(pending));
                awaitCondition(
                        () -> {
                            var wait = high.telemetry().schedulingDiagnostics();
                            return wait != null
                                    && "DECODE".equals(wait.get("role"))
                                    && f.dispatcherSize() == 1
                                    && f.orderedQueueSize() == 1
                                    && f.executingCount() == 0;
                        });
            } else {
                assertTrue(prefill.releaseRequest(pending));
                awaitCondition(
                        () -> {
                            var wait = high.telemetry().schedulingDiagnostics();
                            return wait != null
                                    && "DECODE".equals(wait.get("role"))
                                    && f.dispatcherSize() == 1
                                    && f.orderedQueueSize() == 1
                                    && f.executingCount() == 0;
                        });
                verify(f.router, Mockito.atLeastOnce())
                        .selectAndRegister(
                                same(high),
                                any(),
                                any(
                                        org.flexlb.balance.strategy.PrefillSelectionStrategy
                                                .Assignment.class));
            }
            assertFalse(highResponse.isDone());
            assertNull(
                    low.committedRoute(),
                    "Lower-priority request committed a route while the higher-priority request still waits for Decode");
            assertNull(
                    lowResponse.copy().completeOnTimeout(null, 500, TimeUnit.MILLISECONDS).get(),
                    "The lower-priority assignment must wait for the higher-priority Decode waiter");

            status.setAvailableKvCacheTokens(1_000L);
            EndpointTestSupport.applyStatus(decode, status).run();
            assertTrue(highResponse.get(2, TimeUnit.SECONDS).isSuccess());
            assertSame(decode, high.committedRoute().decodeEndpoint());
            reportFinished(decode, high);
            reportFinished(prefill, high);
            assertTrue(lowResponse.get(2, TimeUnit.SECONDS).isSuccess());
        }
    }

    private static RequestContext request(
            FlexlbConfig config, String id, long seqLen, int priority, String policyGroup) {
        return request(config, id, seqLen, priority, policyGroup, 1);
    }

    private static RequestContext request(
            FlexlbConfig config,
            String id,
            long seqLen,
            int priority,
            String policyGroup,
            int maxNewTokens) {
        var ctx = new RequestContext(config);
        ctx.setRequest(
                Request.builder()
                        .requestId(id)
                        .seqLen(seqLen)
                        .blockSize(1L)
                        .maxNewTokens(maxNewTokens)
                        .build());
        ctx.setSchedulingMetadata(SchedulingMetadata.of(priority, null, Long.MAX_VALUE, 50));
        if (policyGroup != null) ctx.setRoutingGroup(policyGroup);
        return ctx;
    }

    private static void awaitCondition(BooleanSupplier condition) throws InterruptedException {
        awaitCondition(condition, 3_000L);
    }

    private static void awaitCondition(BooleanSupplier condition, long timeoutMs)
            throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs);
        while (!condition.getAsBoolean()) {
            assertTrue(System.nanoTime() < deadline, "condition not satisfied within timeout");
            Thread.sleep(5L);
        }
    }

    private static void reportFinished(
            org.flexlb.worker.endpoint.WorkerEndpoint endpoint, RequestContext request) {
        var done = new WorkerStatusResponse();
        done.setAlive(true);
        done.setTotalKvCacheTokens(100_000L);
        done.setAvailableKvCacheTokens(100_000L);
        done.setFinishedTaskInfo(
                Map.of(
                        request.getRequestId(),
                        finishedTask(
                                request.getRequestId(),
                                request.getRequest().getSeqLen(),
                                0L,
                                10L)));
        EndpointTestSupport.applyStatus(endpoint, done).run();
    }

    /**
     * Samples the condition under the real lock and runs the test action after releasing it.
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
     * Self-contained multi-worker fixture built directly on RequestLifecycle + QueuedRequestScheduler.
     */
    private static final class Fixture implements AutoCloseable {
        final CapacityNotifier notifier = new CapacityNotifier();
        final EndpointRegistry registry = mock(EndpointRegistry.class);
        final CacheAwareService cache = mock(CacheAwareService.class);
        final List<PrefillEndpoint> prefills = new ArrayList<>();
        final List<DecodeEndpoint> decodes = new ArrayList<>();
        final DecodeStrategy decodeStrategy;
        final RequestRouteSelector router;
        final SchedulerTestServices runtime;
        final RequestLifecycle lifecycle;
        final RequestPreemption preemption;
        final QueuedRequestScheduler scheduler;

        Fixture(
                FlexlbConfig config,
                int prefillCount,
                int decodeCount,
                List<String> prefillGroups,
                List<String> decodeGroups,
                boolean realPreemption) {
            this(
                    config,
                    prefillCount,
                    decodeCount,
                    prefillGroups,
                    decodeGroups,
                    realPreemption,
                    null);
        }

        Fixture(
                FlexlbConfig config,
                int prefillCount,
                int decodeCount,
                List<String> prefillGroups,
                List<String> decodeGroups,
                boolean realPreemption,
                ObservedSchedulerLock lock) {
            var service = mock(ConfigService.class);
            when(service.loadBalanceConfig()).thenReturn(config);
            var capacity = SchedulingTestConfig.capacity(config);

            for (int i = 0; i < prefillCount; i++) {
                String group =
                        prefillGroups != null && i < prefillGroups.size()
                                ? prefillGroups.get(i)
                                : null;
                var ws =
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.PREFILL, group, "127.0.0." + (i + 1), 8080, 8081, null);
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
                String group =
                        decodeGroups != null && i < decodeGroups.size()
                                ? decodeGroups.get(i)
                                : null;
                var ws =
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.DECODE, group, "127.0.0." + (10 + i), 8080, 8081, null);
                var ep = EndpointTestSupport.decode(ws, config);
                ReflectionTestUtils.setField(ep, "capacityNotifier", notifier);
                var alive = new WorkerStatusResponse();
                alive.setAlive(true);
                alive.setTotalKvCacheTokens(100_000L);
                alive.setAvailableKvCacheTokens(100_000L);
                EndpointTestSupport.applyStatus(ep, alive).run();
                decodes.add(ep);
                when(registry.getEndpoint(RoleType.DECODE, ep.ipPort())).thenReturn(ep);
            }

            when(registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null)).thenReturn(prefills);
            when(registry.<DecodeEndpoint>endpoints(RoleType.DECODE, null)).thenReturn(decodes);

            var prefillStrategy =
                    new CostBasedPrefillStrategy(
                            service, registry, cache, mock(CacheMetricsReporter.class));
            this.decodeStrategy = spy(new DecodeStrategy(service, registry));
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
            this.preemption =
                    realPreemption
                            ? new DefaultRequestPreemption(
                                    runtime.requests(),
                                    mock(RequestSchedulerReporter.class),
                                    service,
                                    new DecodePreemptionPlanner())
                            : RequestPreemptionTestSupport.mock();
            this.scheduler =
                    new QueuedRequestScheduler(
                            config,
                            lifecycle,
                            runtime.requests(),
                            router,
                            preemption,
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

        int decodeWaitersCount() {
            var lock =
                    (java.util.concurrent.locks.ReentrantLock)
                            ReflectionTestUtils.getField(scheduler, "lock");
            var queue = ReflectionTestUtils.getField(scheduler, "orderedQueue");
            lock.lock();
            try {
                var scopes = (Map<?, ?>) ReflectionTestUtils.getField(queue, "parkedByScope");
                int count = 0;
                for (var entry : scopes.entrySet()) {
                    var scope = (org.flexlb.balance.queue.SchedulingQueue.WaitScope) entry.getKey();
                    if (scope.role() == RoleType.DECODE) {
                        count += (int) ReflectionTestUtils.getField(entry.getValue(), "count");
                    }
                }
                return count;
            } finally {
                lock.unlock();
            }
        }

        int dispatcherSize() {
            var lock =
                    (java.util.concurrent.locks.ReentrantLock)
                            ReflectionTestUtils.getField(scheduler, "lock");
            var dispatcher =
                    (org.flexlb.balance.queue.RouteDispatcher)
                            ReflectionTestUtils.getField(scheduler, "dispatcher");
            lock.lock();
            try {
                return dispatcher.size();
            } finally {
                lock.unlock();
            }
        }

        int orderedQueueSize() {
            var lock =
                    (java.util.concurrent.locks.ReentrantLock)
                            ReflectionTestUtils.getField(scheduler, "lock");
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
            var lock =
                    (java.util.concurrent.locks.ReentrantLock)
                            ReflectionTestUtils.getField(scheduler, "lock");
            var executing = (Map<?, ?>) ReflectionTestUtils.getField(scheduler, "executing");
            lock.lock();
            try {
                return executing.size();
            } finally {
                lock.unlock();
            }
        }

        int parkedWaitersCount() {
            var lock =
                    (java.util.concurrent.locks.ReentrantLock)
                            ReflectionTestUtils.getField(scheduler, "lock");
            var queue = ReflectionTestUtils.getField(scheduler, "orderedQueue");
            lock.lock();
            try {
                return (int) ReflectionTestUtils.getField(queue, "totalParked");
            } finally {
                lock.unlock();
            }
        }
    }
}
