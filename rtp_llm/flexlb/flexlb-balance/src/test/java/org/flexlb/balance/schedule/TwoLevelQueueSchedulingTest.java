package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.request.Request;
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
import org.flexlb.worker.status.TaskInfo;
import org.flexlb.worker.status.TaskPhase;
import org.flexlb.worker.status.WorkerStatusResponse;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Verifies the two-level QUEUE pipeline end to end: Stage-1 backlog-aware Prefill assignment,
 * Stage-2 per-Prefill ordering/pacing/hard caps, worker retirement recovery, cancellation, and
 * Decode non-HOL waiting + preemption.
 */
@Timeout(15)
class TwoLevelQueueSchedulingTest {
    @Test
    void immediatePolicyEnforcesHardTokenCapAndReleasesWhenEngineFreesTokens() throws Exception {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter()
                .getRoles()
                .getPrefill()
                .getAdmission()
                .setMaxPendingComputeTokens(2_000L);
        try (var f = new Fixture(config, false)) {
            // Seed one running task and one pending task at the 2000-token cap on P1.
            var running =
                    f.p1.tryRegisterSelection("run-1", f.p1.selectionSnapshot(), 2_000L, 100L)
                            .value();
            assertNotNull(running);
            assertEquals(
                    org.flexlb.worker.endpoint.WorkerEndpoint.CommitStatus.COMMITTED,
                    f.p1.confirmSelection(running, event -> {}, 1L));
            var status = new WorkerStatusResponse();
            status.setAlive(true);
            status.setRunningQueryLen(1);
            status.setRunningTaskInfo(
                    Map.of("run-1", runningTask("run-1", 2_000L, 0L, TaskPhase.RUNNING, 20L)));
            EndpointTestSupport.applyStatus(f.p1, status).run();

            var pending =
                    f.p1.tryRegisterSelection("pend-1", f.p1.selectionSnapshot(), 2_000L, 100L)
                            .value();
            assertNotNull(pending);

            var req = request(config, "r-token-cap", 1_500L, 50);
            var future = SchedulerTestServices.entry(f.lifecycle).submit(req);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 1);
            assertFalse(future.isDone(), "request must wait while pending compute tokens are full");

            // Releasing the pending work frees token budget; capacity notification dispatches r.
            assertTrue(f.p1.rollbackSelection(pending));
            f.notifier.notifyChanged(f.p1);
            var response = future.get(2, TimeUnit.SECONDS);
            assertTrue(response.isSuccess(), "must dispatch once pending tokens drop: " + response);
            assertSame(f.p1, req.committedRoute().prefillEndpoint());
        }
    }

    @Test
    void smoothPolicyPacesAndWakesAutomaticallyAsBatchProgresses() throws Exception {
        var config = baseConfig();
        config.queueScheduler()
                .getPrefillDispatch()
                .setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        var smooth = config.queueScheduler().getPrefillDispatch().getSmooth();
        smooth.setBatchTokens(4_000L);
        smooth.setSafetyFloorRatio(0.25);
        smooth.setLeadTimeRatio(0.2);
        smooth.setMinLeadTimeMs(10L);
        smooth.setMaxWaitingRequests(8);
        config.queueScheduler().setCapacityCheckIntervalMs(5_000L);

        try (var f = new Fixture(config, false)) {
            // Seed EWMA batch duration = 120ms via a completed task, then start a running task +
            // 1500 pending tokens (> 1000 safety floor, < 4000 full batch).
            var completed =
                    f.p1.tryRegisterSelection("done-1", f.p1.selectionSnapshot(), 4_000L, 120L)
                            .value();
            assertNotNull(completed);
            f.p1.confirmSelection(completed, event -> {}, 1L);
            var doneStatus = new WorkerStatusResponse();
            doneStatus.setAlive(true);
            doneStatus.setFinishedTaskInfo(
                    Map.of("done-1", finishedTask("done-1", 4_000L, 0L, 120L)));
            EndpointTestSupport.applyStatus(f.p1, doneStatus).run();

            var runReg =
                    f.p1.tryRegisterSelection("run-2", f.p1.selectionSnapshot(), 4_000L, 120L)
                            .value();
            assertNotNull(runReg);
            f.p1.confirmSelection(runReg, event -> {}, 2L);
            var runningStatus = new WorkerStatusResponse();
            runningStatus.setAlive(true);
            runningStatus.setRunningQueryLen(1);
            runningStatus.setRunningTaskInfo(
                    Map.of("run-2", runningTask("run-2", 4_000L, 0L, TaskPhase.RUNNING, 0L)));
            EndpointTestSupport.applyStatus(f.p1, runningStatus).run();

            // Buffer 1500 pending tokens (exceeds floor=1000 so smooth policy initially pauses).
            var buffered =
                    f.p1.tryRegisterSelection("buf-1", f.p1.selectionSnapshot(), 1_500L, 50L)
                            .value();
            assertNotNull(buffered);

            long submittedAt = System.nanoTime();
            var req = request(config, "r-smooth", 1_000L, 50);
            var future = SchedulerTestServices.entry(f.lifecycle).submit(req);
            // Smooth ramp opens > 1500 tokens well before the 5s periodic check without any
            // external notification.
            var response = future.get(2, TimeUnit.SECONDS);
            long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - submittedAt);
            assertTrue(response.isSuccess(), "smooth pacer must wake and dispatch: " + response);
            assertSame(f.p1, req.committedRoute().prefillEndpoint());
            assertTrue(
                    elapsedMs < 1_500L, "must wake via smooth ramp timer, not 5s periodic check");
            assertTrue(f.p1.rollbackSelection(buffered));
        }
    }

    @Test
    void stage2MinComputeDispatchesCachedRequestBeforeColdRequest() throws Exception {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(4);
        config.queueScheduler()
                .getPrefillDispatch()
                .setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        var smooth = config.queueScheduler().getPrefillDispatch().getSmooth();
        smooth.setBatchTokens(1_000L);
        smooth.setSafetyFloorRatio(0.2);
        smooth.setLeadTimeRatio(0.2);
        smooth.setMinLeadTimeMs(20L);
        smooth.setMaxWaitingRequests(8);
        config.queueScheduler()
                .getPrefillDispatch()
                .setQueueOrder(PrefillDispatchConfig.QueueOrder.MIN_COMPUTE);
        try (var f = new Fixture(config, false)) {
            when(f.cache.findMatchingEngines(any()))
                    .thenAnswer(
                            call -> {
                                var query = (org.flexlb.cache.CacheMatchQuery) call.getArgument(0);
                                long hit = "r-hot".equals(query.requestId()) ? 900L : 0L;
                                return new CacheMatchResult(
                                        HostCacheMatch.fromLocalMatches(
                                                Map.of(f.p1.ipPort(), (int) hit)),
                                        CacheMatchSource.LOCAL_SYNC,
                                        0,
                                        1);
                            });

            // Hold 1 RUNNING task + 1 pending (1,000 tokens >= batchTokens) so SMOOTH paces both
            // r-cold and r-hot inside RouteDispatcher(P1) while P1 stays admissible.
            var runStatus = new WorkerStatusResponse();
            runStatus.setAlive(true);
            runStatus.setRunningTaskInfo(
                    Map.of("run-1", runningTask("run-1", 1_000L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(f.p1, runStatus).run();
            var occupied =
                    f.p1.tryRegisterSelection("occ-1", f.p1.selectionSnapshot(), 1_000L, 50L)
                            .value();
            assertNotNull(occupied);

            var cold = request(config, "r-cold", 1_000L, 50);
            var hot = request(config, "r-hot", 1_000L, 50);
            var coldFuture = SchedulerTestServices.entry(f.lifecycle).submit(cold);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 1);
            var hotFuture = SchedulerTestServices.entry(f.lifecycle).submit(hot);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 2);

            // Replace occ-1 (1,000) with a 900-token pending hold so exactly 100 tokens remain:
            // MIN_COMPUTE must pick r-hot (compute=100) ahead of r-cold (1,000), filling the
            // 1,000-token cap so r-cold stays queued.
            var hold =
                    f.p1.tryRegisterSelection("occ-2", f.p1.selectionSnapshot(), 900L, 50L).value();
            assertNotNull(hold);
            assertTrue(f.p1.rollbackSelection(occupied));
            f.notifier.notifyChanged(f.p1);
            var hotResp = hotFuture.get(2, TimeUnit.SECONDS);
            assertTrue(hotResp.isSuccess());
            assertSame(f.p1, hot.committedRoute().prefillEndpoint());
            assertFalse(coldFuture.isDone(), "cold request stays queued while P1 budget is tight");

            // Free the remaining pending blocker -> cold dispatches next.
            assertTrue(f.p1.rollbackSelection(hold));
            var hotFinished = new WorkerStatusResponse();
            hotFinished.setAlive(true);
            hotFinished.setFinishedTaskInfo(
                    Map.of("r-hot", finishedTask("r-hot", 1_000L, 900L, 10L)));
            EndpointTestSupport.applyStatus(f.p1, hotFinished).run();
            var coldResp = coldFuture.get(2, TimeUnit.SECONDS);
            assertTrue(coldResp.isSuccess());
            assertSame(f.p1, cold.committedRoute().prefillEndpoint());
        }
    }

    @Test
    void stage1AccountsForStage2QueuedComputeTokensWhenSpreadingLoad() throws Exception {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        try (var f = new Fixture(config, true)) {
            // Occupy P1's only slot so Stage-2 holds any request assigned to P1; P2 is idle.
            var occP1 =
                    f.p1.tryRegisterSelection("occ-p1", f.p1.selectionSnapshot(), 4_000L, 50L)
                            .value();
            assertNotNull(occP1);

            // Cold request should go to idle P2 because P1 already has 4000 compute tokens.
            var cold = request(config, "r-cold-spread", 1_000L, 50);
            var coldResp =
                    SchedulerTestServices.entry(f.lifecycle).submit(cold).get(2, TimeUnit.SECONDS);
            assertTrue(coldResp.isSuccess());
            assertSame(f.p2, cold.committedRoute().prefillEndpoint());
            assertTrue(f.p1.rollbackSelection(occP1));
        }
    }

    @Test
    void workerRetirementDrainsStage2BackToStage1AndCancelRemovesCleanly() throws Exception {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(4);
        config.queueScheduler()
                .getPrefillDispatch()
                .setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        var smooth = config.queueScheduler().getPrefillDispatch().getSmooth();
        smooth.setBatchTokens(1_000L);
        smooth.setSafetyFloorRatio(0.2);
        smooth.setLeadTimeRatio(0.2);
        smooth.setMinLeadTimeMs(20L);
        smooth.setMaxWaitingRequests(8);
        config.getRouter()
                .getRoles()
                .getPrefill()
                .getSelection()
                .setCacheAffinity(
                        new org.flexlb.config.routing.RoutingConfig.CacheAffinityConfig());
        try (var f = new Fixture(config, true)) {
            // Bias cache heavily toward P1 so both queued requests assign to P1's RouteDispatcher
            // queue while P1 is SMOOTH-paced (admissible, 1 running + 1,000 pending).
            when(f.cache.findMatchingEngines(any()))
                    .thenReturn(
                            new CacheMatchResult(
                                    HostCacheMatch.fromLocalMatches(
                                            Map.of(f.p1.ipPort(), 900, f.p2.ipPort(), 0)),
                                    CacheMatchSource.LOCAL_SYNC,
                                    0,
                                    1));

            var runStatus = new WorkerStatusResponse();
            runStatus.setAlive(true);
            runStatus.setRunningTaskInfo(
                    Map.of("run-p1", runningTask("run-p1", 1_000L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(f.p1, runStatus).run();
            var occupied =
                    f.p1.tryRegisterSelection("occ-p1", f.p1.selectionSnapshot(), 1_000L, 50L)
                            .value();
            assertNotNull(occupied);

            var cancelled = request(config, "r-cancel", 1_000L, 50);
            var survivor = request(config, "r-survivor", 1_000L, 50);
            var cancelFuture = SchedulerTestServices.entry(f.lifecycle).submit(cancelled);
            var survivorFuture = SchedulerTestServices.entry(f.lifecycle).submit(survivor);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 2);

            // Cancel first request while waiting in P1's RouteDispatcher queue.
            f.lifecycle.cancel(cancelled, CancelReason.CLIENT_CANCELLED);
            assertFalse(cancelFuture.get(2, TimeUnit.SECONDS).isSuccess());
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 1);

            // Retire P1: survivor must drain back to main queue, reassign to P2, and succeed.
            EndpointTestSupport.closeAndWait(f.p1);
            var survivorResp = survivorFuture.get(2, TimeUnit.SECONDS);
            assertTrue(
                    survivorResp.isSuccess(), "retired RouteDispatcher request must recover on P2");
            assertSame(f.p2, survivor.committedRoute().prefillEndpoint());
            assertEquals(0, f.p1.selectionSnapshot().outstandingRequests());
        }
    }

    @Test
    void decodeBlockedRequestDoesNotHeadOfLineBlockOtherStage2Requests() throws Exception {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(4);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);
        try (var f = new Fixture(config, false)) {
            // Decode has 500 KV tokens available: rLarge needs 800 (blocked), rSmall needs 100
            // (fits!).
            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(500L);
            EndpointTestSupport.applyStatus(f.decode, dStatus).run();

            var rLarge = request(config, "r-large", 700L, 50, 100);
            var rSmall = request(config, "r-small", 80L, 50, 20);

            var largeFuture = SchedulerTestServices.entry(f.lifecycle).submit(rLarge);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 1);
            assertFalse(largeFuture.isDone(), "large request must block on Decode KV");

            // Submit small request on the same Prefill: must bypass rLarge and dispatch
            // immediately!
            var smallFuture = SchedulerTestServices.entry(f.lifecycle).submit(rSmall);
            var smallResp = smallFuture.get(2, TimeUnit.SECONDS);
            assertTrue(smallResp.isSuccess(), "small request must not be HOL-blocked by rLarge");
            assertSame(f.p1, rSmall.committedRoute().prefillEndpoint());
            assertFalse(largeFuture.isDone());

            // Expand Decode KV -> rLarge wakes and completes on P1.
            dStatus.setAvailableKvCacheTokens(1_000L);
            EndpointTestSupport.applyStatus(f.decode, dStatus).run();
            var largeResp = largeFuture.get(2, TimeUnit.SECONDS);
            assertTrue(largeResp.isSuccess());
            assertSame(f.p1, rLarge.committedRoute().prefillEndpoint());
        }
    }

    @Test
    void singleDecodeKvReleaseWakesSmallRequestBehindManyLargeRequestsOnSamePrefill()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(20L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);
        try (var f = new Fixture(config, false)) {
            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(50L);
            EndpointTestSupport.applyStatus(f.decode, dStatus).run();

            var largeFutures =
                    new java.util.ArrayList<
                            java.util.concurrent.CompletableFuture<
                                    org.flexlb.balance.request.Response>>();
            for (int i = 1; i <= 5; i++) {
                largeFutures.add(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(request(config, "r-large-" + i, 700L, 50, 100)));
            }
            var rSmall = request(config, "r-small", 80L, 50, 20);
            var smallFuture = SchedulerTestServices.entry(f.lifecycle).submit(rSmall);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 6);
            assertFalse(smallFuture.isDone());

            // Single Decode KV release to 200 tokens (fits rSmall=100, not rLarge=800) with no
            // periodic timer firing must immediately wake and dispatch rSmall.
            dStatus.setAvailableKvCacheTokens(200L);
            EndpointTestSupport.applyStatus(f.decode, dStatus).run();
            var smallResp = smallFuture.get(2, TimeUnit.SECONDS);
            assertTrue(
                    smallResp.isSuccess(),
                    "single KV notification must wake rSmall behind large requests");
            assertSame(f.p1, rSmall.committedRoute().prefillEndpoint());
            for (var lf : largeFutures) assertFalse(lf.isDone());
        }
    }

    @Test
    void decodePreemptionFromStage2RecoversEvenIfOriginalPrefillRetires() throws Exception {
        var config = baseConfig();
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        var preemptionConfig = new PreemptionConfig();
        preemptionConfig.setAllowedPreemptionStages(Set.of(PreemptionStage.DECODE_ENGINE_OWNED));
        preemptionConfig.setTimeoutMs(5_000L);
        config.queueScheduler().getOrdering().getPriority().setPreemption(preemptionConfig);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new Fixture(config, true, true)) {
            // Bias Stage-1 cache to P1 so both requests initially target P1.
            when(f.cache.findMatchingEngines(any()))
                    .thenReturn(
                            new CacheMatchResult(
                                    HostCacheMatch.fromLocalMatches(
                                            Map.of(f.p1.ipPort(), 800, f.p2.ipPort(), 0)),
                                    CacheMatchSource.LOCAL_SYNC,
                                    0,
                                    1));

            var low = request(config, "r-low", 100L, 10);
            var lowResp =
                    SchedulerTestServices.entry(f.lifecycle).submit(low).get(2, TimeUnit.SECONDS);
            assertTrue(lowResp.isSuccess());
            assertSame(f.decode, low.committedRoute().decodeEndpoint());
            // Report r-low running on Decode so it is eligible for DECODE_ENGINE_OWNED preemption.
            var decodeRunning = new WorkerStatusResponse();
            decodeRunning.setAlive(true);
            decodeRunning.setTotalKvCacheTokens(100_000L);
            decodeRunning.setAvailableKvCacheTokens(99_000L);
            decodeRunning.setRunningQueryLen(1);
            decodeRunning.setRunningTaskInfo(
                    Map.of("r-low", runningTask("r-low", 100L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(f.decode, decodeRunning).run();

            // High-priority request enters Stage-2 on P1, hits Decode full, and triggers preemption
            // of r-low.
            var high = request(config, "r-high", 100L, 90);
            var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(high);
            RequestProtocolTestSupport.awaitCondition(
                    () -> low.cancellationReason() == CancelReason.PRIORITY_PREEMPTED);

            // Retire P1 while r-high is waiting for Decode capacity to be released.
            EndpointTestSupport.closeAndWait(f.p1);
            // Report r-low finished as priority-cancelled on Decode so r-high acquires the
            // reclaimed Decode reservation and seamlessly pairs with healthy P2.
            var lowCancelled = finishedTask("r-low", 100L, 0L, 20L);
            lowCancelled.setErrorCode(
                    org.flexlb.worker.endpoint.StrategyErrorType.PRIORITY_PREEMPTED.getErrorCode());
            lowCancelled.setPriorityPreemptionProgress(
                    org.flexlb.worker.status.PriorityPreemptionProgress.CANCELED);
            var decodeFreed = new WorkerStatusResponse();
            decodeFreed.setAlive(true);
            decodeFreed.setTotalKvCacheTokens(100_000L);
            decodeFreed.setAvailableKvCacheTokens(100_000L);
            decodeFreed.setFinishedTaskInfo(Map.of("r-low", lowCancelled));
            EndpointTestSupport.applyStatus(f.decode, decodeFreed).run();

            var highResp = highFuture.get(2, TimeUnit.SECONDS);
            assertTrue(
                    highResp.isSuccess(),
                    "reclaimed Decode reservation must pair with healthy P2: " + highResp);
            assertSame(f.p2, high.committedRoute().prefillEndpoint());
            assertSame(f.decode, high.committedRoute().decodeEndpoint());
        }
    }

    @Test
    void unboundRequestCanReplanAcrossGroupsWhilePinnedRequestWaits() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(4);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        var notifier = new CapacityNotifier();
        var registry = mock(EndpointRegistry.class);
        var cache = mock(CacheAwareService.class);
        var service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        var capacity = SchedulingTestConfig.capacity(config);

        var pAStatus =
                org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered(
                        RoleType.PREFILL, "groupA", "127.0.0.1", 8080, 8081, null);
        var pBStatus =
                org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered(
                        RoleType.PREFILL, "groupB", "127.0.0.2", 8080, 8081, null);
        var dAStatus =
                org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered(
                        RoleType.DECODE, "groupA", "127.0.0.10", 8080, 8081, null);
        var dBStatus =
                org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered(
                        RoleType.DECODE, "groupB", "127.0.0.11", 8080, 8081, null);

        var pA =
                EndpointTestSupport.realPrefill(
                        pAStatus,
                        config,
                        null,
                        new RequestRepository(),
                        mock(DeliveryMetricsReporter.class));
        var pB =
                EndpointTestSupport.realPrefill(
                        pBStatus,
                        config,
                        null,
                        new RequestRepository(),
                        mock(DeliveryMetricsReporter.class));
        var decodeA = EndpointTestSupport.decode(dAStatus, config);
        var decodeB = EndpointTestSupport.decode(dBStatus, config);
        for (var ep : List.of(pA, pB, decodeA, decodeB)) {
            org.springframework.test.util.ReflectionTestUtils.setField(
                    ep, "capacityNotifier", notifier);
        }
        var alivePrefill = new WorkerStatusResponse();
        alivePrefill.setAlive(true);
        EndpointTestSupport.applyStatus(pA, alivePrefill).run();
        EndpointTestSupport.applyStatus(pB, alivePrefill).run();
        var aliveDecode = new WorkerStatusResponse();
        aliveDecode.setAlive(true);
        aliveDecode.setTotalKvCacheTokens(100_000L);
        aliveDecode.setAvailableKvCacheTokens(100_000L);
        EndpointTestSupport.applyStatus(decodeA, aliveDecode).run();
        EndpointTestSupport.applyStatus(decodeB, aliveDecode).run();

        when(registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null))
                .thenReturn(List.of(pA, pB));
        when(registry.<DecodeEndpoint>endpoints(RoleType.DECODE, null))
                .thenReturn(List.of(decodeA, decodeB));
        when(registry.getEndpoint(RoleType.PREFILL, pA.ipPort())).thenReturn(pA);
        when(registry.getEndpoint(RoleType.PREFILL, pB.ipPort())).thenReturn(pB);
        when(registry.getEndpoint(RoleType.DECODE, decodeA.ipPort())).thenReturn(decodeA);
        when(registry.getEndpoint(RoleType.DECODE, decodeB.ipPort())).thenReturn(decodeB);

        var prefillStrategy =
                new CostBasedPrefillStrategy(
                        service, registry, cache, mock(CacheMetricsReporter.class));
        var decodeStrategy = org.mockito.Mockito.spy(new DecodeStrategy(service, registry));
        var model = mock(ModelMetaConfig.class);
        when(model.requiredRoles()).thenReturn(List.of(RoleType.PREFILL, RoleType.DECODE));
        var router =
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
                };
        var requests = new RequestRepository();
        var reporter = mock(RequestSchedulerReporter.class);
        var deliveryReporter = mock(DeliveryMetricsReporter.class);
        var engineClient = mock(org.flexlb.worker.rpc.EngineGrpcClient.class);
        var runtime =
                new SchedulerTestServices(
                        requests,
                        registry,
                        deliveryReporter,
                        reporter,
                        new EngineRequestCanceller(engineClient),
                        service,
                        engineClient);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                runtime,
                                service,
                                deliveryReporter,
                                mock(TheoryCacheHitReporter.class),
                                router,
                                RequestPreemptionTestSupport.mock(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        try {
            // Bias Stage-1 selection to pA (groupA) while request.routingGroup() stays null.
            when(cache.findMatchingEngines(any()))
                    .thenReturn(
                            new CacheMatchResult(
                                    HostCacheMatch.fromLocalMatches(
                                            Map.of(pA.ipPort(), 900, pB.ipPort(), 0)),
                                    CacheMatchSource.LOCAL_SYNC,
                                    0,
                                    1));

            // 1. rA1 fills decodeA.
            var rA1 = request(config, "r-a1", 1_000L, 50);
            assertTrue(
                    SchedulerTestServices.entry(lifecycle)
                            .submit(rA1)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            assertSame(pA, rA1.committedRoute().prefillEndpoint());
            assertSame(decodeA, rA1.committedRoute().decodeEndpoint());

            // A cache preference for groupA does not pin this request to the occupied Decode.
            var flexible = request(config, "flexible", 1_000L, 50);
            assertTrue(
                    SchedulerTestServices.entry(lifecycle)
                            .submit(flexible)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            assertSame(pB, flexible.committedRoute().prefillEndpoint());
            assertSame(decodeB, flexible.committedRoute().decodeEndpoint());

            var pinned = request(config, "pinned", 1_000L, 50);
            pinned.setRoutingGroup("groupA");
            var pending = SchedulerTestServices.entry(lifecycle).submit(pinned);
            RequestProtocolTestSupport.awaitCondition(
                    () -> pinned.telemetry().schedulingDiagnostics() != null);
            assertFalse(pending.isDone());
            var finished = new WorkerStatusResponse();
            finished.setAlive(true);
            finished.setTotalKvCacheTokens(100_000L);
            finished.setAvailableKvCacheTokens(100_000L);
            finished.setFinishedTaskInfo(Map.of("r-a1", finishedTask("r-a1", 1000L, 0L, 10L)));
            EndpointTestSupport.applyStatus(decodeA, finished).run();
            assertTrue(pending.get(2, TimeUnit.SECONDS).isSuccess());
            assertSame(decodeA, pinned.committedRoute().decodeEndpoint());
        } finally {
            EndpointTestSupport.closeAndWait(pA);
            EndpointTestSupport.closeAndWait(pB);
            EndpointTestSupport.closeAndWait(decodeA);
            EndpointTestSupport.closeAndWait(decodeB);
            SchedulerTestSupport.shutdown(SchedulerTestSupport.runtime(scheduler));
        }
    }

    @Test
    void decodeBlockedRequestDetachesFromPrefillAndDoesNotBlockSingleSlotPrefill()
            throws Exception {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);
        try (var f = new Fixture(config, false)) {
            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(500L);
            EndpointTestSupport.applyStatus(f.decode, dStatus).run();

            var rLarge = request(config, "r-detach-large", 700L, 50, 100);
            var rSmall = request(config, "r-detach-small", 80L, 50, 20);

            var largeFuture = SchedulerTestServices.entry(f.lifecycle).submit(rLarge);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 1);
            assertFalse(largeFuture.isDone());
            assertEquals(
                    0,
                    f.p1.selectionSnapshot().outstandingRequests(),
                    "Decode-waiting request must not hold a Prefill slot");

            var smallResp =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(rSmall)
                            .get(2, TimeUnit.SECONDS);
            assertTrue(
                    smallResp.isSuccess(),
                    "small request must use the single Prefill slot while rLarge waits in Decode"
                            + " gate");
            assertSame(f.p1, rSmall.committedRoute().prefillEndpoint());
        }
    }

    @Test
    void prefillRetirementWhileWaitingInDecodeGateRecoversToHealthyPrefill() throws Exception {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(4);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);
        try (var f = new Fixture(config, true)) {
            when(f.cache.findMatchingEngines(any()))
                    .thenReturn(
                            new CacheMatchResult(
                                    HostCacheMatch.fromLocalMatches(
                                            Map.of(f.p1.ipPort(), 900, f.p2.ipPort(), 0)),
                                    CacheMatchSource.LOCAL_SYNC,
                                    0,
                                    1));
            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(200L);
            EndpointTestSupport.applyStatus(f.decode, dStatus).run();

            var rLarge = request(config, "r-decode-retire", 700L, 50, 100);
            var future = SchedulerTestServices.entry(f.lifecycle).submit(rLarge);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 1);
            assertFalse(future.isDone());

            // Retire P1 while rLarge is detached inside DecodeDispatchGate, then open Decode KV.
            EndpointTestSupport.closeAndWait(f.p1);
            dStatus.setAvailableKvCacheTokens(1_000L);
            EndpointTestSupport.applyStatus(f.decode, dStatus).run();

            var response = future.get(2, TimeUnit.SECONDS);
            assertTrue(response.isSuccess(), "request must recover from Decode gate onto P2");
            assertSame(f.p2, rLarge.committedRoute().prefillEndpoint());
            assertSame(f.decode, rLarge.committedRoute().decodeEndpoint());
        }
    }

    @Test
    void highPriorityRequestBypassesDecodeSlotFullBackpressureAndPreservesReclaimedDecode()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        var preemptionConfig = new PreemptionConfig();
        preemptionConfig.setAllowedPreemptionStages(Set.of(PreemptionStage.DECODE_ENGINE_OWNED));
        preemptionConfig.setTimeoutMs(5_000L);
        config.queueScheduler().getOrdering().getPriority().setPreemption(preemptionConfig);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new Fixture(config, true, true)) {
            when(f.cache.findMatchingEngines(any()))
                    .thenReturn(
                            new CacheMatchResult(
                                    HostCacheMatch.fromLocalMatches(
                                            Map.of(f.p1.ipPort(), 800, f.p2.ipPort(), 0)),
                                    CacheMatchSource.LOCAL_SYNC,
                                    0,
                                    1));

            // 1. rRunning occupies the only Decode slot at priority 10.
            var running = request(config, "r-running", 100L, 10);
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(running)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            var runningP1Done = new WorkerStatusResponse();
            runningP1Done.setAlive(true);
            runningP1Done.setFinishedTaskInfo(
                    Map.of("r-running", finishedTask("r-running", 100L, 0L, 5L)));
            EndpointTestSupport.applyStatus(f.p1, runningP1Done).run();
            var decodeRunning = new WorkerStatusResponse();
            decodeRunning.setAlive(true);
            decodeRunning.setTotalKvCacheTokens(100_000L);
            decodeRunning.setAvailableKvCacheTokens(99_000L);
            decodeRunning.setRunningQueryLen(1);
            decodeRunning.setRunningTaskInfo(
                    Map.of(
                            "r-running",
                            runningTask("r-running", 100L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(f.decode, decodeRunning).run();

            // 2. Same-priority rLow1 parks in DecodeDispatchGate (SLOT_FULL) and rLow2 stays paused
            // on P1.
            var low1 = request(config, "r-low-1", 100L, 10);
            var low2 = request(config, "r-low-2", 100L, 10);
            var low1Future = SchedulerTestServices.entry(f.lifecycle).submit(low1);
            var low2Future = SchedulerTestServices.entry(f.lifecycle).submit(low2);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 2);
            assertFalse(low1Future.isDone());
            assertFalse(low2Future.isDone());

            // 3. High-priority request bypasses Decode backpressure and preempts rRunning; even if
            // P1 gets occupied during preemption wait, reclaimed Decode pairs with healthy P2.
            var high = request(config, "r-high-bypass", 100L, 90);
            var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(high);
            RequestProtocolTestSupport.awaitCondition(
                    () -> running.cancellationReason() == CancelReason.PRIORITY_PREEMPTED);

            var occP1 =
                    f.p1.tryRegisterSelection("occ-p1-busy", f.p1.selectionSnapshot(), 100L, 10L)
                            .value();
            assertNotNull(occP1);
            var cancelled = finishedTask("r-running", 100L, 0L, 20L);
            cancelled.setErrorCode(
                    org.flexlb.worker.endpoint.StrategyErrorType.PRIORITY_PREEMPTED.getErrorCode());
            cancelled.setPriorityPreemptionProgress(
                    org.flexlb.worker.status.PriorityPreemptionProgress.CANCELED);
            var decodeFreed = new WorkerStatusResponse();
            decodeFreed.setAlive(true);
            decodeFreed.setTotalKvCacheTokens(100_000L);
            decodeFreed.setAvailableKvCacheTokens(100_000L);
            decodeFreed.setFinishedTaskInfo(Map.of("r-running", cancelled));
            EndpointTestSupport.applyStatus(f.decode, decodeFreed).run();

            var highResp = highFuture.get(2, TimeUnit.SECONDS);
            assertTrue(
                    highResp.isSuccess(),
                    "high-priority request must bypass Decode backpressure and preserve reclaimed"
                            + " Decode: "
                            + highResp);
            assertSame(f.p2, high.committedRoute().prefillEndpoint());
            assertSame(f.decode, high.committedRoute().decodeEndpoint());
            assertTrue(f.p1.rollbackSelection(occP1));
        }
    }

    @Test
    void unpinnedRequestDeferredFromDispatcherReroutesToOpenGroupInsteadOfFastParking()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler()
                .getPrefillDispatch()
                .setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        config.queueScheduler().getPrefillDispatch().getSmooth().setBatchTokens(1_000L);
        config.queueScheduler().getPrefillDispatch().getSmooth().setSafetyFloorRatio(0.0);
        config.queueScheduler().getPrefillDispatch().getSmooth().setLeadTimeRatio(0.0);
        config.queueScheduler().getPrefillDispatch().getSmooth().setMinLeadTimeMs(0L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        var notifier = new CapacityNotifier();
        var registry = mock(EndpointRegistry.class);
        var cache = mock(CacheAwareService.class);
        var service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        var capacity = SchedulingTestConfig.capacity(config);

        var pA =
                EndpointTestSupport.realPrefill(
                        org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered(
                                RoleType.PREFILL, "groupA", "127.0.0.1", 8080, 8081, null),
                        config,
                        null,
                        new RequestRepository(),
                        mock(DeliveryMetricsReporter.class));
        var pB =
                EndpointTestSupport.realPrefill(
                        org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered(
                                RoleType.PREFILL, "groupB", "127.0.0.2", 8080, 8081, null),
                        config,
                        null,
                        new RequestRepository(),
                        mock(DeliveryMetricsReporter.class));
        var decodeA =
                EndpointTestSupport.decode(
                        org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered(
                                RoleType.DECODE, "groupA", "127.0.0.10", 8080, 8081, null),
                        config);
        var decodeB =
                EndpointTestSupport.decode(
                        org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered(
                                RoleType.DECODE, "groupB", "127.0.0.11", 8080, 8081, null),
                        config);
        for (var ep : List.of(pA, pB, decodeA, decodeB)) {
            org.springframework.test.util.ReflectionTestUtils.setField(
                    ep, "capacityNotifier", notifier);
        }
        var alivePrefill = new WorkerStatusResponse();
        alivePrefill.setAlive(true);
        EndpointTestSupport.applyStatus(pA, alivePrefill).run();
        EndpointTestSupport.applyStatus(pB, alivePrefill).run();
        var aliveDecode = new WorkerStatusResponse();
        aliveDecode.setAlive(true);
        aliveDecode.setTotalKvCacheTokens(100_000L);
        aliveDecode.setAvailableKvCacheTokens(100_000L);
        EndpointTestSupport.applyStatus(decodeA, aliveDecode).run();
        EndpointTestSupport.applyStatus(decodeB, aliveDecode).run();

        when(registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null))
                .thenReturn(List.of(pA, pB));
        when(registry.<DecodeEndpoint>endpoints(RoleType.DECODE, null))
                .thenReturn(List.of(decodeA, decodeB));
        when(registry.getEndpoint(RoleType.PREFILL, pA.ipPort())).thenReturn(pA);
        when(registry.getEndpoint(RoleType.PREFILL, pB.ipPort())).thenReturn(pB);
        when(registry.getEndpoint(RoleType.DECODE, decodeA.ipPort())).thenReturn(decodeA);
        when(registry.getEndpoint(RoleType.DECODE, decodeB.ipPort())).thenReturn(decodeB);

        var prefillStrategy =
                new CostBasedPrefillStrategy(
                        service, registry, cache, mock(CacheMetricsReporter.class));
        var decodeStrategy = new DecodeStrategy(service, registry);
        var model = mock(ModelMetaConfig.class);
        when(model.requiredRoles()).thenReturn(List.of(RoleType.PREFILL, RoleType.DECODE));
        var router =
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
                };
        var requests = new RequestRepository();
        var reporter = mock(RequestSchedulerReporter.class);
        var deliveryReporter = mock(DeliveryMetricsReporter.class);
        var engineClient = mock(org.flexlb.worker.rpc.EngineGrpcClient.class);
        var runtime =
                new SchedulerTestServices(
                        requests,
                        registry,
                        deliveryReporter,
                        reporter,
                        new EngineRequestCanceller(engineClient),
                        service,
                        engineClient);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                runtime,
                                service,
                                deliveryReporter,
                                mock(TheoryCacheHitReporter.class),
                                router,
                                RequestPreemptionTestSupport.mock(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        try {
            // Seed EWMA on pA and hold pA busy with 1 running + 1 pending task so SMOOTH queues
            // rUnpinned inside RouteDispatcher(pA) rather than dispatching immediately.
            var warmup = new WorkerStatusResponse();
            warmup.setAlive(true);
            warmup.setRunningQueryLen(1);
            warmup.setWaitingQueryLen(1);
            warmup.setRunningTaskInfo(
                    Map.of(
                            "ext-run",
                            runningTask("ext-run", 1_000L, 0L, TaskPhase.RUNNING, 0L),
                            "ext-wait",
                            runningTask("ext-wait", 1_000L, 0L, TaskPhase.PENDING, 0L)));
            EndpointTestSupport.applyStatus(pA, warmup).run();
            org.springframework.test.util.ReflectionTestUtils.setField(
                    pA, "ewmaBatchDurationMs", 60_000.0);

            // Bias cache heavily toward pA (computeTokens=100 vs pB=10_000) so unpinned request
            // plans onto groupA first even while pA has running+pending work.
            when(cache.findMatchingEngines(any()))
                    .thenReturn(
                            new CacheMatchResult(
                                    HostCacheMatch.fromLocalMatches(
                                            Map.of(pA.ipPort(), 9_900, pB.ipPort(), 0)),
                                    CacheMatchSource.LOCAL_SYNC,
                                    0,
                                    1));

            var rUnpinned = request(config, "r-unpinned", 10_000L, 50);
            var rUnpinnedFuture = SchedulerTestServices.entry(lifecycle).submit(rUnpinned);
            RequestProtocolTestSupport.awaitCondition(
                    () -> pA.plannedComputeTokens() > 0L && scheduler.blockedRequestCount() == 1);
            assertFalse(rUnpinnedFuture.isDone());

            // Now saturate decodeA and park a groupA-pinned waiter so groupA Decode becomes
            // contended (SLOT_FULL) while groupB stays completely free.
            var decodeAFull = new WorkerStatusResponse();
            decodeAFull.setAlive(true);
            decodeAFull.setTotalKvCacheTokens(100_000L);
            decodeAFull.setAvailableKvCacheTokens(99_000L);
            decodeAFull.setRunningQueryLen(1);
            decodeAFull.setRunningTaskInfo(
                    Map.of("ext-d", runningTask("ext-d", 100L, 0L, TaskPhase.RUNNING, 5L)));
            EndpointTestSupport.applyStatus(decodeA, decodeAFull).run();

            var rPinnedA = request(config, "r-pinned-a", 1_000L, 50);
            rPinnedA.setRoutingGroup("groupA");
            var rPinnedAFuture = SchedulerTestServices.entry(lifecycle).submit(rPinnedA);
            RequestProtocolTestSupport.awaitCondition(() -> scheduler.blockedRequestCount() == 2);
            assertFalse(rPinnedAFuture.isDone());

            // Release pA so RouteDispatcher polls rUnpinned -> shouldDeferToMainQueueForDecode
            // defers it back to orderedQueue; because policyGroup is null, it must reroute
            // immediately to open (pB, decodeB) instead of fast-parking on groupA.
            var pAIdle = new WorkerStatusResponse();
            pAIdle.setAlive(true);
            EndpointTestSupport.applyStatus(pA, pAIdle).run();

            var response = rUnpinnedFuture.get(2, TimeUnit.SECONDS);
            assertTrue(response.isSuccess());
            assertSame(pB, rUnpinned.committedRoute().prefillEndpoint());
            assertSame(decodeB, rUnpinned.committedRoute().decodeEndpoint());
            assertEquals(0L, pA.plannedComputeTokens());
        } finally {
            EndpointTestSupport.closeAndWait(pA);
            EndpointTestSupport.closeAndWait(pB);
            EndpointTestSupport.closeAndWait(decodeA);
            EndpointTestSupport.closeAndWait(decodeB);
            SchedulerTestSupport.shutdown(SchedulerTestSupport.runtime(scheduler));
        }
    }

    @Test
    void selectionSnapshotFailureInRunTaskFinallyStillReleasesPlannedLoadAndSlots()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        org.springframework.test.util.ReflectionTestUtils.setField(
                config.getInternalRuntime(), "queuePlannerThreads", 1);

        var notifier = new CapacityNotifier();
        var registry = mock(EndpointRegistry.class);
        var cache = mock(CacheAwareService.class);
        var service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        var capacity = SchedulingTestConfig.capacity(config);

        var realP1 =
                EndpointTestSupport.realPrefill(
                        EndpointTestSupport.workerStatus(RoleType.PREFILL, "127.0.0.1", 8080, 8081),
                        config,
                        null,
                        new RequestRepository(),
                        mock(DeliveryMetricsReporter.class));
        org.springframework.test.util.ReflectionTestUtils.setField(
                realP1, "capacityNotifier", notifier);
        var alivePrefill = new WorkerStatusResponse();
        alivePrefill.setAlive(true);
        EndpointTestSupport.applyStatus(realP1, alivePrefill).run();

        var p1 = org.mockito.Mockito.spy(realP1);
        var decode =
                EndpointTestSupport.decode(
                        EndpointTestSupport.workerStatus(RoleType.DECODE, "127.0.0.10", 8080, 8081),
                        config);
        org.springframework.test.util.ReflectionTestUtils.setField(
                decode, "capacityNotifier", notifier);
        var aliveDecode = new WorkerStatusResponse();
        aliveDecode.setAlive(true);
        aliveDecode.setTotalKvCacheTokens(100_000L);
        aliveDecode.setAvailableKvCacheTokens(100_000L);
        EndpointTestSupport.applyStatus(decode, aliveDecode).run();

        when(registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null)).thenReturn(List.of(p1));
        when(registry.<DecodeEndpoint>endpoints(RoleType.DECODE, null)).thenReturn(List.of(decode));
        when(registry.getEndpoint(RoleType.PREFILL, p1.ipPort())).thenReturn(p1);
        when(registry.getEndpoint(RoleType.DECODE, decode.ipPort())).thenReturn(decode);

        var prefillStrategy =
                new CostBasedPrefillStrategy(
                        service, registry, cache, mock(CacheMetricsReporter.class));
        var decodeStrategy = new DecodeStrategy(service, registry);
        var model = mock(ModelMetaConfig.class);
        when(model.requiredRoles()).thenReturn(List.of(RoleType.PREFILL, RoleType.DECODE));
        var router =
                new RequestRouteSelector(
                        registry,
                        prefillStrategy,
                        decodeStrategy,
                        mock(VitStrategy.class),
                        mock(EncoderStrategy.class),
                        model);
        var requests = new RequestRepository();
        var reporter = mock(RequestSchedulerReporter.class);
        var deliveryReporter = mock(DeliveryMetricsReporter.class);
        var engineClient = mock(org.flexlb.worker.rpc.EngineGrpcClient.class);
        var runtime =
                new SchedulerTestServices(
                        requests,
                        registry,
                        deliveryReporter,
                        reporter,
                        new EngineRequestCanceller(engineClient),
                        service,
                        engineClient);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                runtime,
                                service,
                                deliveryReporter,
                                mock(TheoryCacheHitReporter.class),
                                router,
                                RequestPreemptionTestSupport.mock(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        try {
            var r1 = request(config, "r-snap-fail", 500L, 50);
            var threwOnce = new java.util.concurrent.atomic.AtomicBoolean();
            org.mockito.Mockito.doAnswer(
                            inv -> {
                                if (r1.committedRoute() != null
                                        && threwOnce.compareAndSet(false, true)) {
                                    throw new IllegalStateException("injected snapshot failure");
                                }
                                return inv.callRealMethod();
                            })
                    .when(p1)
                    .selectionSnapshot();

            assertTrue(
                    SchedulerTestServices.entry(lifecycle)
                            .submit(r1)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            RequestProtocolTestSupport.awaitCondition(
                    () -> threwOnce.get() && p1.plannedComputeTokens() == 0L);

            // The single planner slot must not have leaked; a follow-on request still completes.
            var r2 = request(config, "r-after-snap-fail", 500L, 50);
            assertTrue(
                    SchedulerTestServices.entry(lifecycle)
                            .submit(r2)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            RequestProtocolTestSupport.awaitCondition(() -> p1.plannedComputeTokens() == 0L);
        } finally {
            org.springframework.test.util.ReflectionTestUtils.setField(
                    lifecycle, "processingFailure", null);
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(decode);
            SchedulerTestSupport.shutdown(SchedulerTestSupport.runtime(scheduler));
        }
    }

    private static FlexlbConfig baseConfig() {
        var config = SchedulingTestConfig.newConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(25L);
        return config;
    }

    private static RequestContext request(
            FlexlbConfig config, String id, long seqLen, int priority) {
        return request(config, id, seqLen, priority, 1);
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

    /**
     * Wires real Prefill and Decode endpoints with a queued scheduler for two-level contract tests.
     */
    private static final class Fixture implements AutoCloseable {
        final FlexlbConfig config;
        final CapacityNotifier notifier = new CapacityNotifier();
        final EndpointRegistry registry = mock(EndpointRegistry.class);
        final CacheAwareService cache = mock(CacheAwareService.class);
        final PrefillEndpoint p1;
        final PrefillEndpoint p2;
        final DecodeEndpoint decode;
        final QueuedRequestScheduler scheduler;
        final RequestLifecycle lifecycle;

        Fixture(FlexlbConfig config, boolean twoPrefills) {
            this(config, twoPrefills, false);
        }

        Fixture(FlexlbConfig config, boolean twoPrefills, boolean realPreemption) {
            this.config = config;
            var service = mock(ConfigService.class);
            when(service.loadBalanceConfig()).thenReturn(config);
            var capacity = SchedulingTestConfig.capacity(config);
            this.p1 = prefill("127.0.0.1");
            this.p2 = twoPrefills ? prefill("127.0.0.2") : null;
            this.decode =
                    EndpointTestSupport.decode(
                            EndpointTestSupport.workerStatus(
                                    RoleType.DECODE, "127.0.0.10", 8080, 8081),
                            config);
            org.springframework.test.util.ReflectionTestUtils.setField(
                    decode, "capacityNotifier", notifier);
            var decodeStatus = new WorkerStatusResponse();
            decodeStatus.setAlive(true);
            decodeStatus.setTotalKvCacheTokens(100_000L);
            decodeStatus.setAvailableKvCacheTokens(100_000L);
            EndpointTestSupport.applyStatus(decode, decodeStatus).run();

            var prefills = twoPrefills ? List.of(p1, p2) : List.of(p1);
            when(registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null)).thenReturn(prefills);
            when(registry.<DecodeEndpoint>endpoints(RoleType.DECODE, null))
                    .thenReturn(List.of(decode));
            when(registry.getEndpoint(RoleType.PREFILL, p1.ipPort())).thenReturn(p1);
            if (p2 != null) {
                when(registry.getEndpoint(RoleType.PREFILL, p2.ipPort())).thenReturn(p2);
            }
            when(registry.getEndpoint(RoleType.DECODE, decode.ipPort())).thenReturn(decode);

            var prefillStrategy =
                    new CostBasedPrefillStrategy(
                            service, registry, cache, mock(CacheMetricsReporter.class));
            var decodeStrategy = new DecodeStrategy(service, registry);
            var model = mock(ModelMetaConfig.class);
            when(model.requiredRoles()).thenReturn(List.of(RoleType.PREFILL, RoleType.DECODE));
            var router =
                    new RequestRouteSelector(
                            registry,
                            prefillStrategy,
                            decodeStrategy,
                            mock(VitStrategy.class),
                            mock(EncoderStrategy.class),
                            model);
            var requests = new RequestRepository();
            var reporter = mock(RequestSchedulerReporter.class);
            var deliveryReporter = mock(DeliveryMetricsReporter.class);
            var engineClient = mock(org.flexlb.worker.rpc.EngineGrpcClient.class);
            var runtime =
                    new SchedulerTestServices(
                            requests,
                            registry,
                            deliveryReporter,
                            reporter,
                            new EngineRequestCanceller(engineClient),
                            service,
                            engineClient);
            RequestPreemption preemption =
                    realPreemption
                            ? new DefaultRequestPreemption(
                                    requests, reporter, service, new DecodePreemptionPlanner())
                            : RequestPreemptionTestSupport.mock();
            this.scheduler =
                    (QueuedRequestScheduler)
                            SchedulerTestSupport.create(
                                    runtime,
                                    service,
                                    deliveryReporter,
                                    mock(TheoryCacheHitReporter.class),
                                    router,
                                    preemption,
                                    notifier);
            this.lifecycle = SchedulerTestServices.lifecycle(this.scheduler);
        }

        @Override
        public void close() {
            EndpointTestSupport.closeAndWait(p1);
            if (p2 != null) EndpointTestSupport.closeAndWait(p2);
            EndpointTestSupport.closeAndWait(decode);
            SchedulerTestSupport.shutdown(SchedulerTestSupport.runtime(scheduler));
        }

        private PrefillEndpoint prefill(String ip) {
            var endpoint =
                    EndpointTestSupport.realPrefill(
                            EndpointTestSupport.workerStatus(RoleType.PREFILL, ip, 8080, 8081),
                            config,
                            null,
                            new RequestRepository(),
                            mock(DeliveryMetricsReporter.class));
            org.springframework.test.util.ReflectionTestUtils.setField(
                    endpoint, "capacityNotifier", notifier);
            var status = new WorkerStatusResponse();
            status.setAlive(true);
            EndpointTestSupport.applyStatus(endpoint, status).run();
            return endpoint;
        }
    }
}
