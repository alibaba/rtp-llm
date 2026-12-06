package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.strategy.CostBasedPrefillStrategy;
import org.flexlb.balance.strategy.DecodeStrategy;
import org.flexlb.balance.strategy.EncoderStrategy;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.RoleSelection;
import org.flexlb.balance.strategy.SelectionResult;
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
import org.flexlb.worker.endpoint.CapacityKey;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.EncoderEndpoint;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.EndpointTestSupport;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.status.TaskInfo;
import org.flexlb.worker.status.TaskPhase;
import org.flexlb.worker.status.WorkerStatusResponse;
import org.flexlb.worker.status.WorkerStatusTestSupport;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.mockito.Mockito;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Probes subtle multi-role scheduling bad cases: P/D dual-pressure deadlock, cross-Prefill
 * priority and FIFO inversion under Decode pressure, KV probe exhaustion while Stage-1 is
 * non-empty, cancelled KV probe starvation, SMOOTH burst protection, multi-group 0-Prefill
 * isolation, concurrent retirement/cancel races, Prefill-full Decode rollback, and PDFUSION /
 * ENCODER role pipelines.
 */
@Timeout(15)
class TwoLevelQueueBadCaseTest {
    @Test
    void dualPressurePrefillAndDecodeInterleavedReleaseNeverDeadlocksOrLeaks() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new MultiWorkerFixture(config, 2, 2, null, null)) {
            // Fill both (P1, D1) and (P2, D2).
            var r1 = request(config, "r1", 500L, 50, null);
            var r2 = request(config, "r2", 500L, 50, null);
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(r1)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(r2)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            assertEquals(1L, f.prefills.get(0).selectionSnapshot().outstandingRequests());
            assertEquals(1L, f.prefills.get(1).selectionSnapshot().outstandingRequests());
            assertEquals(1L, f.decodes.get(0).selectionSnapshot().usage().occupiedRequests());
            assertEquals(1L, f.decodes.get(1).selectionSnapshot().usage().occupiedRequests());

            // Submit 4 more requests under dual pressure (both Prefill and Decode full).
            var queued = new ArrayList<RequestContext>();
            var futures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 3; i <= 6; i++) {
                var req = request(config, "r" + i, 500L, 50, null);
                queued.add(req);
                futures.add(SchedulerTestServices.entry(f.lifecycle).submit(req));
            }
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 4);

            // Step 1: Release ONLY r1's Prefill (Decode still 100% full).
            // Must NOT hold-and-wait occupy Prefill while Decode is blocked!
            var r1Route = r1.committedRoute();
            finishPrefill(r1Route.prefillEndpoint(), "r1");
            Thread.sleep(60L);
            assertEquals(
                    0L,
                    r1Route.prefillEndpoint().selectionSnapshot().outstandingRequests(),
                    "Prefill must remain unreserved while all Decode slots are full (no hold-and-wait)");
            for (var fut : futures) assertFalse(fut.isDone());

            // Step 2: Release r1's Decode -> exactly 1 queued request must complete immediately.
            finishDecode(r1Route.decodeEndpoint(), "r1");
            RequestProtocolTestSupport.awaitCondition(
                    () -> futures.stream().filter(CompletableFuture::isDone).count() == 1);
            assertEquals(1L, f.prefills.get(0).selectionSnapshot().outstandingRequests());
            assertEquals(1L, f.prefills.get(1).selectionSnapshot().outstandingRequests());
            assertEquals(1L, f.decodes.get(0).selectionSnapshot().usage().occupiedRequests());
            assertEquals(1L, f.decodes.get(1).selectionSnapshot().usage().occupiedRequests());

            // Step 3: Release r2 and every completed request until all 6 finish with empty ledgers.
            var r2Route = r2.committedRoute();
            finishPrefill(r2Route.prefillEndpoint(), "r2");
            finishDecode(r2Route.decodeEndpoint(), "r2");

            var released = new java.util.HashSet<String>();
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3);
            while (released.size() < futures.size() && System.nanoTime() < deadline) {
                for (int i = 0; i < futures.size(); i++) {
                    String id = "r" + (i + 3);
                    if (futures.get(i).isDone() && released.add(id)) {
                        var route = queued.get(i).committedRoute();
                        finishPrefill(route.prefillEndpoint(), id);
                        finishDecode(route.decodeEndpoint(), id);
                    }
                }
                if (released.size() < futures.size()) Thread.sleep(1L);
            }
            assertEquals(
                    futures.size(),
                    released.size(),
                    () ->
                            "deadlocked: released="
                                    + released
                                    + " ordered="
                                    + f.orderedQueueSize()
                                    + " dispatcher="
                                    + f.dispatcherSize()
                                    + " decodeWaiters="
                                    + f.decodeWaitersCount()
                                    + " blocked="
                                    + f.scheduler.blockedRequestCount()
                                    + " p0="
                                    + f.prefills.get(0).selectionSnapshot().outstandingRequests()
                                    + " p1="
                                    + f.prefills.get(1).selectionSnapshot().outstandingRequests()
                                    + " d0="
                                    + f.decodes
                                            .get(0)
                                            .selectionSnapshot()
                                            .usage()
                                            .occupiedRequests()
                                    + " d1="
                                    + f.decodes
                                            .get(1)
                                            .selectionSnapshot()
                                            .usage()
                                            .occupiedRequests());
            for (var fut : futures) {
                assertTrue(fut.get(2, TimeUnit.SECONDS).isSuccess());
            }
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 0);
            for (var p : f.prefills) assertEquals(0L, p.selectionSnapshot().outstandingRequests());
            for (var d : f.decodes)
                assertEquals(0L, d.selectionSnapshot().usage().occupiedRequests());
        }
    }

    @Test
    void crossPrefillPriorityOrderInDecodeGateWhenDecodeReleasesOneSlot() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);

            // Occupy the sole Decode slot with r0 (priority 50, small seqLen).
            var r0 = request(config, "r0", 100L, 50, null);
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(r0)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());

            // Route low-priority request (priority=10) onto P1 first -> parks on Decode.
            f.biasCache(p1, 900, p2, 0);
            var rLow = request(config, "r-low-p1", 1_000L, 10, null);
            var lowFuture = SchedulerTestServices.entry(f.lifecycle).submit(rLow);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);

            // Route high-priority request (priority=90) onto P2 second -> parks on Decode ahead of
            // rLow.
            f.biasCache(p1, 0, p2, 900);
            var rHigh = request(config, "r-high-p2", 1_000L, 90, null);
            var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(rHigh);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 2 && f.scheduler.blockedRequestCount() == 2);

            // Release the sole Decode slot: rHigh (priority 90 on P2) MUST win over rLow (priority
            // 10 on P1).
            var r0Route = r0.committedRoute();
            finishPrefill(r0Route.prefillEndpoint(), "r0");
            finishDecode(r0Route.decodeEndpoint(), "r0");
            RequestProtocolTestSupport.awaitCondition(
                    () -> highFuture.isDone() || lowFuture.isDone());
            assertTrue(
                    highFuture.isDone(),
                    "cross-Prefill priority inversion under Decode backpressure!");
            assertFalse(lowFuture.isDone(), "low-priority request must still wait");
            assertTrue(highFuture.get(2, TimeUnit.SECONDS).isSuccess());
            assertSame(p2, rHigh.committedRoute().prefillEndpoint());
        }
    }

    @Test
    void crossPrefillPriorityOrderAcrossPausedPrefillQueuesWhenDecodeGateDrains() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(2L);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);

            // Fill both Decode slots with occ1 and occ2.
            var occ1 = request(config, "occ1", 100L, 50, null);
            var occ2 = request(config, "occ2", 100L, 50, null);
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(occ1)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(occ2)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());

            // Park high-priority blocker rBlocker (priority=80) under Decode backpressure so
            // blockedMaxPriority == 80.
            f.biasCache(p1, 900, p2, 0);
            var rBlocker = request(config, "r-blocker-80", 1_000L, 80, null);
            var blockerFuture = SchedulerTestServices.entry(f.lifecycle).submit(rBlocker);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);

            // Park rLow (priority=10) on P1 FIRST -> blocked under Decode backpressure.
            f.biasCache(p1, 900, p2, 0);
            var rLow = request(config, "r-low-10-p1", 1_000L, 10, null);
            var lowFuture = SchedulerTestServices.entry(f.lifecycle).submit(rLow);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 2);

            // Park rMid (priority=70) on P2 SECOND -> blocked under Decode backpressure.
            f.biasCache(p1, 0, p2, 900);
            var rMid = request(config, "r-mid-70-p2", 1_000L, 70, null);
            var midFuture = SchedulerTestServices.entry(f.lifecycle).submit(rMid);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 3);

            // Release both Decode slots: slot 1 goes to rBlocker (prio 80); when rBlocker succeeds,
            // decodeGate enters draining probe (1 permit) to pick from pausedQueues.
            // Slot 2 MUST go to rMid (prio 70 on P2), NOT rLow (prio 10 on P1)!
            finishPrefill(occ1.committedRoute().prefillEndpoint(), "occ1");
            finishDecode(occ1.committedRoute().decodeEndpoint(), "occ1");
            finishPrefill(occ2.committedRoute().prefillEndpoint(), "occ2");
            finishDecode(occ2.committedRoute().decodeEndpoint(), "occ2");

            assertTrue(blockerFuture.get(2, TimeUnit.SECONDS).isSuccess());
            RequestProtocolTestSupport.awaitCondition(
                    () -> midFuture.isDone() || lowFuture.isDone());
            assertTrue(
                    midFuture.isDone(),
                    "cross-Prefill priority inversion across pausedQueues! rLow(prio=10) on P1 stole the Decode slot from rMid(prio=70) on P2");
            assertFalse(lowFuture.isDone(), "rLow(prio=10) must still wait behind rMid(prio=70)");
            assertSame(p2, rMid.committedRoute().prefillEndpoint());
        }
    }

    @Test
    void twoReleasedDecodeSlotsAdmitTwoEqualPriorityRequestsAcrossPrefills() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(2L);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);

            // Fill both Decode slots with occ1 and occ2.
            var occ1 = request(config, "occ1", 100L, 50, null);
            var occ2 = request(config, "occ2", 100L, 50, null);
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(occ1)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(occ2)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());

            // Per-request cache affinity: r-gate, r1-p1, r3-p1 hit P1; r2-p2 hits P2.
            f.biasCacheByRequest(
                    Map.of(
                            "r-gate", Map.of(p1.ipPort(), 900, p2.ipPort(), 0),
                            "r1-p1", Map.of(p1.ipPort(), 900, p2.ipPort(), 0),
                            "r2-p2", Map.of(p1.ipPort(), 0, p2.ipPort(), 900),
                            "r3-p1", Map.of(p1.ipPort(), 900, p2.ipPort(), 0)));

            var rGate = request(config, "r-gate", 1_000L, 50, null);
            var fGate = SchedulerTestServices.entry(f.lifecycle).submit(rGate);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);

            // r1 (seq=1) parks FIRST.
            var r1 = request(config, "r1-p1", 1_000L, 50, null);
            var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 2);

            // r2 (seq=2) parks SECOND.
            var r2 = request(config, "r2-p2", 1_000L, 50, null);
            var f2 = SchedulerTestServices.entry(f.lifecycle).submit(r2);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 3);

            // r3 (seq=3, NEWER than r2) parks THIRD.
            var r3 = request(config, "r3-p1", 1_000L, 50, null);
            var f3 = SchedulerTestServices.entry(f.lifecycle).submit(r3);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 4);

            // Cancel r1 -> P1's head is now r3 (seq=3), P2's head is r2 (seq=2), yet P1 is STILL
            // ahead of P2 in pausedQueues!
            f.lifecycle.cancel(r1, CancelReason.CLIENT_CANCELLED);
            assertFalse(f1.get(2, TimeUnit.SECONDS).isSuccess());

            // Independent planners may finish in either order, but they share two Decode slots.
            finishPrefill(occ1.committedRoute().prefillEndpoint(), "occ1");
            finishDecode(occ1.committedRoute().decodeEndpoint(), "occ1");
            finishPrefill(occ2.committedRoute().prefillEndpoint(), "occ2");
            finishDecode(occ2.committedRoute().decodeEndpoint(), "occ2");

            var pending = Map.of(rGate, fGate, r2, f2, r3, f3);
            RequestProtocolTestSupport.awaitCondition(
                    () ->
                            pending.values().stream().filter(CompletableFuture::isDone).count() == 2
                                    && f.scheduler.blockedRequestCount() == 1
                                    && f.decodeWaitersCount() + f.dispatcherSize() == 1);
            var admitted =
                    pending.entrySet().stream().filter(entry -> entry.getValue().isDone()).toList();
            for (var entry : admitted) {
                assertTrue(entry.getValue().get().isSuccess());
                var route = entry.getKey().committedRoute();
                finishPrefill(route.prefillEndpoint(), entry.getKey().getRequestId());
                finishDecode(route.decodeEndpoint(), entry.getKey().getRequestId());
            }
            for (var entry : pending.entrySet()) {
                var response = entry.getValue().get(2, TimeUnit.SECONDS);
                assertTrue(response.isSuccess());
                var prefill =
                        response.getServerStatus().stream()
                                .filter(server -> server.getRole() == RoleType.PREFILL)
                                .findFirst()
                                .orElseThrow();
                assertEquals((entry.getKey() == r2 ? p2 : p1).ipPort(), prefill.getLogicalIpPort());
            }
        }
    }

    @Test
    void blockedDecodeRequestsRetryOncePerCapacityChange() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);

        // Two groups: groupA has P_A + D_A (only 200 KV free), groupB has 0 Prefills so a groupB
        // request stays in Stage-1 orderedQueue (orderedQueue.size() > 0).
        try (var f = new MultiWorkerFixture(config, 1, 1, List.of("groupA"), List.of("groupA"))) {
            var dA = f.decodes.get(0);
            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(200L);
            EndpointTestSupport.applyStatus(dA, dStatus).run();

            // Keep Stage-1 orderedQueue non-empty with a groupB request (0 healthy Prefills).
            var rNoPrefill = request(config, "r-groupB-stage1", 100L, 50, "groupB", 10);
            var fNoPrefill = SchedulerTestServices.entry(f.lifecycle).submit(rNoPrefill);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 1);

            // Park 3 oversized (800 KV) groupA requests in Stage-2 while Decode has 200 KV free.
            var largeFutures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 1; i <= 3; i++) {
                largeFutures.add(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(request(config, "r-large-" + i, 700L, 50, "groupA", 100)));
            }
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 4 && f.scheduler.blockedRequestCount() == 4);

            // All three groupA requests still exceed the new capacity.
            Mockito.clearInvocations(f.decodeStrategy);
            dStatus.setAvailableKvCacheTokens(250L);
            EndpointTestSupport.applyStatus(dA, dStatus).run();
            Thread.sleep(80L);
            long callsAfterKvUpdate =
                    Mockito.mockingDetails(f.decodeStrategy).getInvocations().stream()
                            .filter(
                                    inv ->
                                            ("checkAvailableGroups"
                                                                    .equals(
                                                                            inv.getMethod()
                                                                                    .getName())
                                                            || "selectAndRegister"
                                                                    .equals(
                                                                            inv.getMethod()
                                                                                    .getName()))
                                                    && "groupA".equals(inv.getArgument(1)))
                            .count();
            assertEquals(
                    1L,
                    callsAfterKvUpdate,
                    "ScopeThrottle must probe only 1 head waiter under pure-KV limit and"
                            + " immediately brake without waking all 3 oversized waiters: "
                            + callsAfterKvUpdate);

            // Submit another groupB request to wake the scheduler loop while orderedQueue is
            // non-empty: must NOT trigger any further Decode probes on groupA!
            var rNoPrefill2 = request(config, "r-groupB-stage1-2", 100L, 50, "groupB", 10);
            SchedulerTestServices.entry(f.lifecycle).submit(rNoPrefill2);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 5);
            Thread.sleep(80L);
            long callsAfterWakeup =
                    Mockito.mockingDetails(f.decodeStrategy).getInvocations().stream()
                            .filter(
                                    inv ->
                                            ("checkAvailableGroups"
                                                                    .equals(
                                                                            inv.getMethod()
                                                                                    .getName())
                                                            || "selectAndRegister"
                                                                    .equals(
                                                                            inv.getMethod()
                                                                                    .getName()))
                                                    && "groupA".equals(inv.getArgument(1)))
                            .count();
            assertEquals(
                    callsAfterKvUpdate,
                    callsAfterWakeup,
                    "an unrelated arrival must not restart previously blocked attempts");
            assertFalse(fNoPrefill.isDone());
            for (var lf : largeFutures) assertFalse(lf.isDone());
        }
    }

    @Test
    void cancellingInflightCascadedKvProbeImmediatelyWakesNextSmallPeer() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(20L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var decode = f.decodes.get(0);
            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(50L);
            EndpointTestSupport.applyStatus(decode, dStatus).run();

            var rLarge = request(config, "r-large", 700L, 50, null, 100);
            var rSmall1 = request(config, "r-small-1", 80L, 50, null, 20);
            var rSmall2 = request(config, "r-small-2", 80L, 50, null, 20);
            SchedulerTestServices.entry(f.lifecycle).submit(rLarge);
            var fSmall1 = SchedulerTestServices.entry(f.lifecycle).submit(rSmall1);
            var fSmall2 = SchedulerTestServices.entry(f.lifecycle).submit(rSmall2);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 3);

            // Pause rSmall1 inside choosePrefill so we can cancel it while it holds the cascaded KV
            // probe permit.
            var small1Entered = new CountDownLatch(1);
            var releaseSmall1 = new CountDownLatch(1);
            doAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if ("r-small-1".equals(ctx.getRequestId())) {
                                    small1Entered.countDown();
                                    releaseSmall1.await(3, TimeUnit.SECONDS);
                                }
                                return inv.callRealMethod();
                            })
                    .when(f.router)
                    .choosePrefill(any(), any());

            // Release KV to 200 -> rLarge probes & cascades 1 permit to rSmall1.
            dStatus.setAvailableKvCacheTokens(200L);
            EndpointTestSupport.applyStatus(decode, dStatus).run();
            assertTrue(small1Entered.await(2, TimeUnit.SECONDS), "rSmall1 must receive KV probe");

            // Cancel rSmall1 while it holds the KV probe permit, then let it unwind.
            f.lifecycle.cancel(rSmall1, CancelReason.CLIENT_CANCELLED);
            releaseSmall1.countDown();
            assertFalse(fSmall1.get(2, TimeUnit.SECONDS).isSuccess());

            // rSmall2 MUST immediately inherit the refunded KV probe permit without waiting 60s!
            assertTrue(
                    fSmall2.get(2, TimeUnit.SECONDS).isSuccess(),
                    "cancelling in-flight KV probe starved rSmall2 until periodic timer");
        }
    }

    @Test
    void smoothPacingIsNotBypassedWhenDecodeReleasesManySlotsAtOnce() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(4L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);

            // Seed P1 with 10,000ms EWMA duration (very slow batch) and 1 RUNNING task so floor is
            // 2,000 tokens and ramp takes seconds.
            var seed =
                    p1.tryRegisterSelection("seed", p1.selectionSnapshot(), 10_000L, 10_000L)
                            .value();
            p1.confirmSelection(seed, ignored -> {}, 1L);
            var seedDone = new WorkerStatusResponse();
            seedDone.setAlive(true);
            seedDone.setFinishedTaskInfo(
                    Map.of("seed", finishedTask("seed", 10_000L, 0L, 10_000L)));
            EndpointTestSupport.applyStatus(p1, seedDone).run();

            var active =
                    p1.tryRegisterSelection("active", p1.selectionSnapshot(), 10_000L, 10_000L)
                            .value();
            p1.confirmSelection(active, ignored -> {}, 1L);
            var activeRunning = new WorkerStatusResponse();
            activeRunning.setAlive(true);
            activeRunning.setRunningQueryLen(1);
            activeRunning.setRunningTaskInfo(
                    Map.of("active", runningTask("active", 10_000L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(p1, activeRunning).run();

            // Occupy all 4 Decode slots first.
            var blockers = new ArrayList<DecodeEndpoint.RequestRegistration>();
            for (int i = 0; i < 4; i++) {
                blockers.add(
                        decode.tryRegisterSelection(
                                        "d-occ-" + i, decode.selectionSnapshot(), 10L, 10L, 50)
                                .value());
            }

            // Submit 3 requests of 2,000 tokens each -> all 3 block on Decode.
            var f1 =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "s1", 2_000L, 50, null));
            var f2 =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "s2", 2_000L, 50, null));
            var f3 =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "s3", 2_000L, 50, null));
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 3);

            // Suddenly release ALL 4 Decode slots at once!
            for (var reg : blockers) decode.releaseRequest(reg);

            // SMOOTH floor is 2,000 tokens -> ONLY 1 of {s1, s2, s3} (2,000 tokens) may dispatch
            // immediately; the other 2 MUST remain held back by SMOOTH pacing.
            var firstDone = (Response) CompletableFuture.anyOf(f1, f2, f3).get(2, TimeUnit.SECONDS);
            assertTrue(firstDone.isSuccess());
            Thread.sleep(100L);
            long doneCount = List.of(f1, f2, f3).stream().filter(CompletableFuture::isDone).count();
            assertEquals(
                    1L,
                    doneCount,
                    "Decode burst release bypassed SMOOTH token floor and flooded Prefill");
            assertEquals(2, f.scheduler.blockedRequestCount());
        }
    }

    @Test
    void groupWithZeroHealthyPrefillsDoesNotBlockOtherGroupAndRecoversWhenPrefillReturns()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(16);

        try (var f =
                new MultiWorkerFixture(
                        config, 2, 2, List.of("groupA", "groupB"), List.of("groupA", "groupB"))) {
            var pA = f.prefills.get(0);
            var pB = f.prefills.get(1);
            var dB = f.decodes.get(1);

            // Remove groupA's sole Prefill from active endpoints so groupA has 0 healthy Prefills.
            when(f.registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null))
                    .thenReturn(List.of(pB));

            var groupAFutures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 1; i <= 10; i++) {
                groupAFutures.add(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(request(config, "rA-" + i, 500L, 50, "groupA")));
            }
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.scheduler.blockedRequestCount() == 10);

            // GroupB requests must all succeed immediately without being blocked by groupA's
            // outage.
            for (int i = 1; i <= 5; i++) {
                var rB = request(config, "rB-" + i, 500L, 50, "groupB");
                var resp =
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(rB)
                                .get(2, TimeUnit.SECONDS);
                assertTrue(resp.isSuccess(), "groupB must not be blocked by groupA outage");
                assertSame(pB, rB.committedRoute().prefillEndpoint());
                assertSame(dB, rB.committedRoute().decodeEndpoint());
            }
            for (var fa : groupAFutures) assertFalse(fa.isDone());

            // Bring groupA's Prefill back online -> all 10 groupA requests must wake and succeed.
            when(f.registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null))
                    .thenReturn(List.of(pA, pB));
            f.notifier.notifyChanged(pA);
            for (var fa : groupAFutures) {
                assertTrue(
                        fa.get(2, TimeUnit.SECONDS).isSuccess(),
                        "groupA requests must recover when groupA Prefill becomes healthy");
            }
        }
    }

    @Test
    void concurrentCancelPrefillRetireAndDecodeReleaseRecoversCleanlyWithZeroLeaks()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(2L);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var decode = f.decodes.get(0);

            // Fill both Decode slots.
            var occ1 =
                    decode.tryRegisterSelection("occ-1", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();
            var occ2 =
                    decode.tryRegisterSelection("occ-2", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();

            // Bias all 3 requests onto P1 while Decode is full.
            f.biasCache(Map.of(p1.ipPort(), 900, p2.ipPort(), 0));
            var r1 = request(config, "r1-cancel", 1_000L, 50, null);
            var r2 = request(config, "r2-recover", 1_000L, 50, null);
            var r3 = request(config, "r3-recover", 1_000L, 50, null);
            var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);
            var f2 = SchedulerTestServices.entry(f.lifecycle).submit(r2);
            var f3 = SchedulerTestServices.entry(f.lifecycle).submit(r3);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 3);

            // Simultaneously cancel r1, retire P1, and release both Decode slots.
            f.lifecycle.cancel(r1, CancelReason.CLIENT_CANCELLED);
            EndpointTestSupport.closeAndWait(p1);
            decode.releaseRequest(occ1);
            decode.releaseRequest(occ2);

            assertFalse(f1.get(2, TimeUnit.SECONDS).isSuccess());
            assertTrue(f2.get(2, TimeUnit.SECONDS).isSuccess());
            assertTrue(f3.get(2, TimeUnit.SECONDS).isSuccess());
            assertSame(p2, r2.committedRoute().prefillEndpoint());
            assertSame(p2, r3.committedRoute().prefillEndpoint());
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 0);
            assertEquals(0L, p1.selectionSnapshot().outstandingRequests());
            assertEquals(2L, p2.selectionSnapshot().outstandingRequests());
            assertEquals(2L, decode.selectionSnapshot().usage().occupiedRequests());
        }
    }

    @Test
    void prefillCapacityFullDuringStage2RollsBackDecodeReservationAndRetriesCleanly()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(2L);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);

            // Inject a race: right before assigned-Prefill selectAndRegister runs, an external
            // reservation occupies P1's sole slot so registerAssigned(P1) returns CAPACITY_FULL
            // without leaking Decode reservations.
            var externalHolder = new AtomicReference<PrefillEndpoint.RequestRegistration>();
            var raced = new AtomicInteger();
            doAnswer(
                            inv -> {
                                if (raced.incrementAndGet() == 1) {
                                    externalHolder.set(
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

            var r1 = request(config, "r1-race", 500L, 50, null);
            var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);

            // Wait until the race triggers and r1 falls back cleanly without leaking Decode.
            RequestProtocolTestSupport.awaitCondition(() -> externalHolder.get() != null);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 1);
            assertFalse(f1.isDone());
            assertEquals(
                    0L,
                    decode.selectionSnapshot().usage().occupiedRequests(),
                    "Decode reservation leaked when Prefill returned CAPACITY_FULL!");
            assertEquals(1L, p1.selectionSnapshot().outstandingRequests());

            // Release the concurrent Prefill holder -> r1 must wake and succeed cleanly.
            assertTrue(p1.releaseRequest(externalHolder.get()));
            assertTrue(f1.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(1L, p1.selectionSnapshot().outstandingRequests());
            assertEquals(1L, decode.selectionSnapshot().usage().occupiedRequests());
        }
    }

    @Test
    void pdFusionAndEncoderSingleStageRoutesWorkWithoutCrossTalk() throws Exception {
        // 1. Pure PDFUSION (2-stage Prefill queue, NO Decode)
        var fusionConfig = baseConfig();
        fusionConfig.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        fusionConfig.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        try (var f = new RoleOnlyFixture(fusionConfig, RoleType.PDFUSION)) {
            var r1 = request(fusionConfig, "fusion-1", 500L, 50, null);
            var r2 = request(fusionConfig, "fusion-2", 500L, 50, null);
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(r1)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            var f2 = SchedulerTestServices.entry(f.lifecycle).submit(r2);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 1);
            assertFalse(f2.isDone());

            var r1Route = r1.committedRoute();
            finishPrefill(r1Route.prefillEndpoint(), "fusion-1");
            assertTrue(f2.get(2, TimeUnit.SECONDS).isSuccess());
            Mockito.verifyNoInteractions(f.decodeStrategy);
        }

        // 2. Pure ENCODER (1-stage orderedQueue, NO PrefillDispatchQueues)
        var encoderConfig = baseConfig();
        encoderConfig.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        encoderConfig.getRouter().getRoles().getEncoder().setMaxRequests(1);
        try (var f = new RoleOnlyFixture(encoderConfig, RoleType.ENCODER)) {
            var e1 = encoderRequest(encoderConfig, "enc-1");
            var e2 = encoderRequest(encoderConfig, "enc-2");
            assertTrue(
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(e1)
                            .get(2, TimeUnit.SECONDS)
                            .isSuccess());
            var f2 = SchedulerTestServices.entry(f.lifecycle).submit(e2);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 1);
            assertFalse(f2.isDone());

            var e1Route = e1.committedRoute();
            var encReg =
                    (EncoderEndpoint.RequestRegistration)
                            e1Route.role(RoleType.ENCODER).registration();
            assertTrue(f.encoder.releaseRequest(encReg));
            assertTrue(f2.get(2, TimeUnit.SECONDS).isSuccess());
        }
    }

    @Test
    void decodeGateDispatchRespectsPrefillMaxPendingComputeTokensCap() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter()
                .getRoles()
                .getPrefill()
                .getAdmission()
                .setMaxPendingComputeTokens(2_000L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(3L);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);

            // Keep 1 RUNNING task on P1 so maxPendingComputeTokens (2,000) is active (not idle
            // cross-line).
            var active =
                    p1.tryRegisterSelection("active", p1.selectionSnapshot(), 1_000L, 1_000L)
                            .value();
            p1.confirmSelection(active, ignored -> {}, 1L);
            var activeRunning = new WorkerStatusResponse();
            activeRunning.setAlive(true);
            activeRunning.setRunningQueryLen(1);
            activeRunning.setRunningTaskInfo(
                    Map.of("active", runningTask("active", 1_000L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(p1, activeRunning).run();

            // Occupy all 3 Decode slots.
            var blockers = new ArrayList<DecodeEndpoint.RequestRegistration>();
            for (int i = 0; i < 3; i++) {
                blockers.add(
                        decode.tryRegisterSelection(
                                        "d-occ-" + i, decode.selectionSnapshot(), 10L, 10L, 50)
                                .value());
            }

            // Escalating priorities (10 -> 20 -> 30) park on Decode backpressure (2,000 compute
            // tokens each).
            var f1 =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "p1-10", 2_000L, 10, null));
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);
            var f2 =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "p1-20", 2_000L, 20, null));
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 2 && f.scheduler.blockedRequestCount() == 2);
            var f3 =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "p1-30", 2_000L, 30, null));
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 3 && f.scheduler.blockedRequestCount() == 3);

            // Release all 3 Decode slots at once: P1's maxPendingComputeTokens is 2,000, so ONLY
            // the highest-priority request (p1-30, 2,000 tokens) may dispatch; p1-20 and p1-10
            // MUST NOT bypass PrefillDispatchPolicy!
            for (var reg : blockers) decode.releaseRequest(reg);

            assertTrue(f3.get(2, TimeUnit.SECONDS).isSuccess());
            Thread.sleep(100L);
            assertFalse(
                    f2.isDone(),
                    "DecodeDispatchGate bypassed Prefill maxPendingComputeTokens=2000 and dispatched "
                            + p1.selectionSnapshot().pendingComputeTokens()
                            + " pending tokens to P1!");
            assertFalse(f1.isDone());
        }
    }

    @Test
    void decodeGateDispatchRespectsSmoothPacingOnMultiPriorityBurst() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(3L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);

            // Seed P1 with 10,000ms EWMA duration and 1 RUNNING task (10ms elapsed -> floor=2,000).
            var seed =
                    p1.tryRegisterSelection("seed", p1.selectionSnapshot(), 10_000L, 10_000L)
                            .value();
            p1.confirmSelection(seed, ignored -> {}, 1L);
            var seedDone = new WorkerStatusResponse();
            seedDone.setAlive(true);
            seedDone.setFinishedTaskInfo(
                    Map.of("seed", finishedTask("seed", 10_000L, 0L, 10_000L)));
            EndpointTestSupport.applyStatus(p1, seedDone).run();

            var active =
                    p1.tryRegisterSelection("active", p1.selectionSnapshot(), 10_000L, 10_000L)
                            .value();
            p1.confirmSelection(active, ignored -> {}, 1L);
            var activeRunning = new WorkerStatusResponse();
            activeRunning.setAlive(true);
            activeRunning.setRunningQueryLen(1);
            activeRunning.setRunningTaskInfo(
                    Map.of("active", runningTask("active", 10_000L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(p1, activeRunning).run();

            var blockers = new ArrayList<DecodeEndpoint.RequestRegistration>();
            for (int i = 0; i < 3; i++) {
                blockers.add(
                        decode.tryRegisterSelection(
                                        "d-occ-" + i, decode.selectionSnapshot(), 10L, 10L, 50)
                                .value());
            }

            // Escalating priorities (10 -> 20 -> 30) park on Decode backpressure.
            var f1 =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "s-10", 2_000L, 10, null));
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);
            var f2 =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "s-20", 2_000L, 20, null));
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 2 && f.scheduler.blockedRequestCount() == 2);
            var f3 =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "s-30", 2_000L, 30, null));
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 3 && f.scheduler.blockedRequestCount() == 3);

            // Release all 3 Decode slots at once: DecodeDispatchGate.pollReady() never consults
            // PrefillDispatchPolicy (SMOOTH), so ALL THREE (6,000 tokens = 3x floor!) blast to P1!
            for (var reg : blockers) decode.releaseRequest(reg);

            assertTrue(f3.get(2, TimeUnit.SECONDS).isSuccess());
            Thread.sleep(100L);
            assertFalse(
                    f2.isDone() || f1.isDone(),
                    "DecodeDispatchGate completely bypassed SMOOTH pacing and blasted "
                            + p1.selectionSnapshot().pendingComputeTokens()
                            + " pending tokens (3x the 2,000 floor) onto P1!");
        }
    }

    @Test
    void stage1LoadBalancingAccountsForRequestsPinnedToPrefillInDecodeGate() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(4L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);

            // Put 1 slow RUNNING task + 2,000 pending on P1 so SMOOTH holds r1 inside
            // RouteDispatcher(P1), while temporarily occupying P2 so r1 selects P1.
            var seed =
                    p1.tryRegisterSelection("seed", p1.selectionSnapshot(), 10_000L, 10_000L)
                            .value();
            p1.confirmSelection(seed, ignored -> {}, 1L);
            var seedDone = new WorkerStatusResponse();
            seedDone.setAlive(true);
            seedDone.setFinishedTaskInfo(
                    Map.of("seed", finishedTask("seed", 10_000L, 0L, 10_000L)));
            EndpointTestSupport.applyStatus(p1, seedDone).run();

            var active =
                    p1.tryRegisterSelection("active", p1.selectionSnapshot(), 100L, 10_000L)
                            .value();
            p1.confirmSelection(active, ignored -> {}, 1L);
            var activeRunning = new WorkerStatusResponse();
            activeRunning.setAlive(true);
            activeRunning.setRunningQueryLen(1);
            activeRunning.setRunningTaskInfo(
                    Map.of("active", runningTask("active", 100L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(p1, activeRunning).run();
            var p1Floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();

            // Place r1 (10,000 tokens, cache hit 500 -> 9,500 compute tokens) onto P1 -> queues
            // inside RouteDispatcher(P1).
            f.biasCache(p1, 9_500, p2, 0);
            var r1 = request(config, "r1-heavy-p1", 10_000L, 10, null);
            SchedulerTestServices.entry(f.lifecycle).submit(r1);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.dispatcherSize() == 1 && f.scheduler.blockedRequestCount() == 1);

            // Now remove cache bias completely: P1 has queued tokens in RouteDispatcher while P2
            // has 0! Route planning MUST see P1's backlog and assign r2 to idle P2.
            long p1VisibleTokens = f.totalQueuedTokens(p1);
            assertTrue(
                    p1VisibleTokens > 0L,
                    "Stage-1 visible queued tokens for P1 dropped to 0 even though r1 is queued"
                            + " in RouteDispatcher!");
            f.biasCache(p1, 0, p2, 0);
            var r2 = request(config, "r2-spread-to-p2", 1_000L, 90, null);
            var f2 = SchedulerTestServices.entry(f.lifecycle).submit(r2);
            try {
                assertTrue(f2.get(2, TimeUnit.SECONDS).isSuccess());
                assertSame(
                        p2,
                        r2.committedRoute().prefillEndpoint(),
                        "Route planning must route r2 to idle P2 while P1 has queued tokens in"
                                + " RouteDispatcher");
            } finally {
                p1.releaseRequest(p1Floor);
            }
        }
    }

    @Test
    void decodeReleaseSkipsFullPrefillAndDispatchesWaitingRequestOnIdlePrefill() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var decode = f.decodes.get(0);

            // Occupy Decode with an external holder.
            var dOcc =
                    decode.tryRegisterSelection("d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();

            // Park r2 (priority 50, on P2) then r1 (priority 90, on P1) under Decode backpressure.
            f.biasCache(p1, 0, p2, 900);
            var r2 = request(config, "r2-idle-p2", 1_000L, 50, null);
            var f2 = SchedulerTestServices.entry(f.lifecycle).submit(r2);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);

            f.biasCache(p1, 900, p2, 0);
            var r1 = request(config, "r1-full-p1", 1_000L, 90, null);
            var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 2 && f.scheduler.blockedRequestCount() == 2);

            // Now P1 becomes FULL (external holder occupies P1's sole slot) while P2 stays IDLE.
            var p1Occ =
                    p1.tryRegisterSelection("p1-occ", p1.selectionSnapshot(), 500L, 500L).value();

            // Release the sole Decode slot: full P1 must NOT block progress — high-priority r1
            // skips full P1 and dispatches immediately onto idle P2!
            decode.releaseRequest(dOcc);
            assertTrue(
                    f1.get(2, TimeUnit.SECONDS).isSuccess(),
                    "full P1 blocked/starved dispatch onto idle P2 when Decode released 1 slot");
            assertSame(p2, r1.committedRoute().prefillEndpoint());
            assertFalse(f2.isDone());

            // Cleanup: release P1 and r1 so r2 can finish cleanly.
            p1.releaseRequest(p1Occ);
            var r1Route = r1.committedRoute();
            finishPrefill(r1Route.prefillEndpoint(), "r1-full-p1");
            finishDecode(r1Route.decodeEndpoint(), "r1-full-p1");
            assertTrue(f2.get(2, TimeUnit.SECONDS).isSuccess());
        }
    }

    @Test
    void prefillBackpressureAfterDecodeWaitRebalancesToIdlePrefill() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var decode = f.decodes.get(0);

            var dOcc =
                    decode.tryRegisterSelection("d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();

            // r1 parks under Decode backpressure.
            f.biasCache(p1, 900, p2, 0);
            var r1 = request(config, "r1-rebalance", 1_000L, 50, null);
            var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);

            // While r1 waited in DecodeDispatchGate, P1 became FULL with a heavy 5,000-token task
            // while P2 is completely IDLE (so Stage-1 cost favors P2 over waiting on P1).
            var p1Occ =
                    p1.tryRegisterSelection("p1-occ", p1.selectionSnapshot(), 5_000L, 500L).value();

            // Release Decode: P1 is full while P2 is idle. Under "any stage failure returns to
            // global queue", r1 would rebalance onto idle P2 instead of staying pinned to full P1!
            decode.releaseRequest(dOcc);
            try {
                assertTrue(
                        f1.get(1, TimeUnit.SECONDS).isSuccess(),
                        "r1 hit Prefill CAPACITY_FULL on P1 after Decode wait and stayed pinned to full P1 instead of returning to global queue to use idle P2!");
                assertSame(p2, r1.committedRoute().prefillEndpoint());
            } finally {
                p1.releaseRequest(p1Occ);
            }
        }
    }

    @Test
    void decodeWakeReservationMustNotAcquirePrefillEndpointLockUnderSchedulerLock()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(4);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var p1 = spy(f.prefills.get(0));
            f.prefills.set(0, p1);
            when(f.registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null))
                    .thenReturn(List.of(p1));
            when(f.registry.getEndpoint(RoleType.PREFILL, p1.ipPort())).thenReturn(p1);
            var decode = f.decodes.get(0);

            var schedulerLock =
                    (java.util.concurrent.locks.ReentrantLock)
                            ReflectionTestUtils.getField(f.scheduler, "lock");
            var nestedSnapshotCalls = new AtomicInteger();
            doAnswer(
                            inv -> {
                                if (schedulerLock.isHeldByCurrentThread()) {
                                    nestedSnapshotCalls.incrementAndGet();
                                }
                                return inv.callRealMethod();
                            })
                    .when(p1)
                    .selectionSnapshot();

            var dOcc =
                    decode.tryRegisterSelection("d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();

            var r1 = request(config, "r1-lock-order", 500L, 50, null);
            var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);

            nestedSnapshotCalls.set(0);
            decode.releaseRequest(dOcc);
            assertTrue(f1.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(
                    0,
                    nestedSnapshotCalls.get(),
                    "scheduler must never call PrefillEndpoint.selectionSnapshot() while holding"
                            + " its global lock");
        }
    }

    @Test
    void fastParkBatchTruncationMustNotStarveFollowingSmallKvRequestUntilPeriodicCheck()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);
            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(200L);
            EndpointTestSupport.applyStatus(decode, dStatus).run();

            // 1. Seed CapacityWaitQueue(DECODE) with 200 KV headroom via one oversized request.
            var rSeed = request(config, "r-seed-large", 700L, 50, null, 100);
            SchedulerTestServices.entry(f.lifecycle).submit(rSeed);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 1 && f.scheduler.blockedRequestCount() == 1);

            // 2. Occupy P1's sole slot so rSmall parks on PREFILL after bypassing Decode KV
            // headroom.
            var p1Occ =
                    p1.tryRegisterSelection("p1-occ", p1.selectionSnapshot(), 100L, 10L).value();

            // 3. Enqueue 16 oversized requests (= decisionBatchSize) followed by 1 fitting small
            // request.
            for (int i = 1; i <= 16; i++) {
                SchedulerTestServices.entry(f.lifecycle)
                        .submit(request(config, "r-large-" + i, 700L, 50, null, 100));
            }
            var rSmall = request(config, "r-small-tail", 80L, 50, null, 20);
            var smallFuture = SchedulerTestServices.entry(f.lifecycle).submit(rSmall);
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 17 && f.scheduler.blockedRequestCount() == 18);

            // 4. Release P1: rSmall behind 16 fast-parked large requests must dispatch immediately
            // without waiting for the 60s periodic check.
            assertTrue(p1.releaseRequest(p1Occ));
            assertTrue(
                    smallFuture.get(2, TimeUnit.SECONDS).isSuccess(),
                    "small fitting request behind 16 fast-parked entries must not starve until"
                            + " periodic check");
            assertSame(p1, rSmall.committedRoute().prefillEndpoint());
        }
    }

    @Test
    void dualPressureAllPrefillsFullMustNotTriggerBatchStage1ReassignmentStorm() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var decode = f.decodes.get(0);

            var dOcc =
                    decode.tryRegisterSelection("d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();

            // Park 6 requests under Decode backpressure.
            var futures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 1; i <= 6; i++) {
                futures.add(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(request(config, "r-dual-" + i, 500L, 50, null)));
            }
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 6 && f.scheduler.blockedRequestCount() == 6);

            // Occupy BOTH Prefills so no Prefill in the cluster has capacity.
            var p1Occ =
                    p1.tryRegisterSelection("p1-occ", p1.selectionSnapshot(), 500L, 50L).value();
            var p2Occ =
                    p2.tryRegisterSelection("p2-occ", p2.selectionSnapshot(), 500L, 50L).value();

            Mockito.clearInvocations(f.cache);
            decode.releaseRequest(dOcc);
            Thread.sleep(80L);
            RequestProtocolTestSupport.awaitCondition(() -> f.scheduler.blockedRequestCount() == 6);
            long cacheRequeries =
                    Mockito.mockingDetails(f.cache).getInvocations().stream()
                            .filter(inv -> "findMatchingEngines".equals(inv.getMethod().getName()))
                            .count();
            try {
                assertEquals(
                        0L,
                        cacheRequeries,
                        "releasing Decode while all Prefills are full must not eject all waiters"
                                + " back to Stage-1 cache matching");
            } finally {
                p1.releaseRequest(p1Occ);
                p2.releaseRequest(p2Occ);
            }
        }
    }

    @Test
    void decodeWakeMustResampleFreshPrefillSnapshotWhenHeadWaiterExpires() throws Exception {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        config.queueScheduler().setCapacityCheckIntervalMs(10_000L);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var decode = f.decodes.get(0);

            var dOcc =
                    decode.tryRegisterSelection("d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();

            f.biasCache(p1, 20, p2, 0);
            var r1 = request(config, "r-expiring-head", 500L, 50, null);
            r1.setSchedulingMetadata(
                    SchedulingMetadata.of(50, null, System.currentTimeMillis() + 120L, 50));
            SchedulerTestServices.entry(f.lifecycle).submit(r1);
            RequestProtocolTestSupport.awaitCondition(() -> f.decodeWaitersCount() == 1);

            f.biasCache(p1, 0, p2, 20);
            var r2 = request(config, "r-second-p2", 500L, 50, null);
            var r2Future = SchedulerTestServices.entry(f.lifecycle).submit(r2);
            RequestProtocolTestSupport.awaitCondition(() -> f.decodeWaitersCount() == 2);

            // Clear cache bias so planning picks open P1 once P2 becomes full, then occupy P2
            // before Decode releases.
            f.biasCache(p1, 0, p2, 0);
            var p2Occ =
                    p2.tryRegisterSelection("p2-occ", p2.selectionSnapshot(), 500L, 50L).value();
            try {
                RequestProtocolTestSupport.awaitCondition(
                        () -> System.currentTimeMillis() > r1.getRequestExpiresAtMs() + 10L);
                Mockito.clearInvocations(f.router);
                decode.releaseRequest(dOcc);

                var resp = r2Future.get(5, TimeUnit.SECONDS);
                assertTrue(resp.isSuccess(), "r2 must rebalance cleanly to open P1");
                assertSame(
                        p1,
                        r2.committedRoute().prefillEndpoint(),
                        "r2 must resample fresh P2 snapshot instead of dispatching onto full P2"
                                + " using stale snapshot");
                verify(f.router, never())
                        .selectAndRegister(
                                Mockito.same(r2),
                                any(),
                                Mockito.argThat(
                                        (org.flexlb.balance.strategy.PrefillSelectionStrategy
                                                                .Assignment
                                                        a) -> a != null && a.endpoint() == p2));
            } finally {
                p2.releaseRequest(p2Occ);
            }
        }
    }

    @Test
    void periodicCheckWithEmptyDecodeGateSkipsOpenPrefillSummaryScan() throws Exception {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(3);
        config.queueScheduler()
                .getPrefillDispatch()
                .setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        var smooth = config.queueScheduler().getPrefillDispatch().getSmooth();
        smooth.setBatchTokens(1_000L);
        smooth.setSafetyFloorRatio(0.1);
        smooth.setLeadTimeRatio(0.1);
        smooth.setMinLeadTimeMs(10L);
        smooth.setMaxWaitingRequests(8);
        config.queueScheduler().setCapacityCheckIntervalMs(20L);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);

            // Report 1 running + 1 pending (>= batchTokens=1,000) on P1 so SMOOTH delays r1
            // inside RouteDispatcher(P1) while Decode has no waiters.
            var p1Busy = new WorkerStatusResponse();
            p1Busy.setAlive(true);
            p1Busy.setRunningTaskInfo(
                    Map.of(
                            "p1-run",
                            runningTask("p1-run", 1_000L, 0L, TaskPhase.RUNNING, 10L),
                            "p1-pend",
                            runningTask("p1-pend", 1_100L, 0L, TaskPhase.PENDING, 0L)));
            EndpointTestSupport.applyStatus(p1, p1Busy).run();
            var p2Occ1 =
                    p2.tryRegisterSelection("p2-occ-1", p2.selectionSnapshot(), 500L, 50L).value();
            var p2Occ2 =
                    p2.tryRegisterSelection("p2-occ-2", p2.selectionSnapshot(), 500L, 50L).value();
            var p2Occ3 =
                    p2.tryRegisterSelection("p2-occ-3", p2.selectionSnapshot(), 500L, 50L).value();
            f.biasCache(p1, 20, p2, 0);

            SchedulerTestServices.entry(f.lifecycle)
                    .submit(request(config, "r-empty-decode-gate", 500L, 50, null));
            RequestProtocolTestSupport.awaitCondition(
                    () ->
                            f.scheduler.blockedRequestCount() == 1
                                    && f.orderedQueueSize() == 0
                                    && f.dispatcherSize() == 1
                                    && f.decodeWaitersCount() == 0);

            // Fill P1's remaining slot so P1 is both in RouteDispatcher and admissionBlocked().
            var p1Occ =
                    p1.tryRegisterSelection("p1-occ", p1.selectionSnapshot(), 500L, 50L).value();
            try {
                assertTrue(p1.selectionSnapshot().admissionBlocked());
                Mockito.clearInvocations(f.router);

                Thread.sleep(120L);
                verify(f.router, never()).choosePrefill(any(), any());
                verify(f.router, never())
                        .selectAndRegister(
                                any(),
                                any(),
                                any(
                                        org.flexlb.balance.strategy.PrefillSelectionStrategy
                                                .Assignment.class));
            } finally {
                p1.releaseRequest(p1Occ);
                p2.releaseRequest(p2Occ1);
                p2.releaseRequest(p2Occ2);
                p2.releaseRequest(p2Occ3);
            }
        }
    }

    @Test
    void dualPressurePeriodicWakeMustNotDrainDecodeGateWaiters() throws Exception {
        var config = baseConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        config.queueScheduler().setCapacityCheckIntervalMs(25L);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);

            var dOcc =
                    decode.tryRegisterSelection("d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                            .value();
            var futures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 1; i <= 5; i++) {
                futures.add(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(request(config, "r-dp-" + i, 500L, 50, null)));
            }
            RequestProtocolTestSupport.awaitCondition(() -> f.decodeWaitersCount() == 5);

            var p1Occ =
                    p1.tryRegisterSelection("p1-occ", p1.selectionSnapshot(), 500L, 50L).value();
            try {
                Thread.sleep(150L);
                assertEquals(
                        5,
                        f.decodeWaitersCount(),
                        "periodic wakeAll while the only Prefill is full must keep all waiters"
                                + " parked without draining them");
            } finally {
                p1.releaseRequest(p1Occ);
                decode.releaseRequest(dOcc);
            }

            // Finish each admitted request as it runs so all 5 complete cleanly.
            var remaining = new ArrayList<>(futures);
            long deadline = System.currentTimeMillis() + 5_000L;
            while (!remaining.isEmpty() && System.currentTimeMillis() < deadline) {
                var it = remaining.iterator();
                while (it.hasNext()) {
                    var fut = it.next();
                    if (fut.isDone()) {
                        var resp = fut.get();
                        assertTrue(resp.isSuccess());
                        String reqId = resp.getServerStatus().getFirst().getRequestId();
                        finishPrefill(p1, reqId);
                        finishDecode(decode, reqId);
                        it.remove();
                    }
                }
                if (!remaining.isEmpty()) Thread.sleep(10L);
            }
            assertTrue(remaining.isEmpty(), "all 5 waiters must complete after dual pressure ends");
        }
    }

    @Test
    void stage2NonDecodeRoleBlockedParksCleanlyWithoutLivelock() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(10_000L);

        var vitHealthy = new AtomicBoolean(false);
        var vitProbes = new AtomicInteger(0);
        var vitStatus =
                WorkerStatusTestSupport.createDiscovered(
                        RoleType.VIT, null, "127.0.0.50", 8080, 8081, null);
        var vitEndpoint = mock(WorkerEndpoint.class);
        when(vitEndpoint.getStatus()).thenReturn(vitStatus);
        when(vitEndpoint.acceptsNewRequests()).thenReturn(true);

        var vitStrategy = mock(VitStrategy.class);
        when(vitStrategy.selectAndRegister(any(), any()))
                .thenAnswer(
                        inv -> {
                            vitProbes.incrementAndGet();
                            if (!vitHealthy.get()) {
                                return SelectionResult.blocked(
                                        new CapacityKey(RoleType.VIT, null, null),
                                        Response.error(StrategyErrorType.NO_VIT_WORKER),
                                        Map.of());
                            }
                            return SelectionResult.success(
                                    RoleSelection.auxiliary(
                                            vitEndpoint, vitStatus.topologySnapshot()));
                        });

        try (var f =
                new MultiWorkerFixture(
                        config,
                        1,
                        1,
                        null,
                        null,
                        vitStrategy,
                        List.of(RoleType.VIT, RoleType.PREFILL, RoleType.DECODE))) {
            var future =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "r-vit-blocked", 500L, 50, null));
            RequestProtocolTestSupport.awaitCondition(
                    () ->
                            vitProbes.get() == 1
                                    && f.dispatcherSize() == 0
                                    && f.orderedQueueSize() == 1
                                    && f.decodeWaitersCount() == 0);
            Thread.sleep(120L);
            assertEquals(
                    1,
                    vitProbes.get(),
                    "Stage-2 VIT BLOCKED must park cleanly in OrderedRequestQueue without"
                            + " spinning");
            assertFalse(future.isDone());

            vitHealthy.set(true);
            f.notifier.notifyChanged(vitEndpoint);
            var resp = future.get(5, TimeUnit.SECONDS);
            assertTrue(resp.isSuccess(), "request must wake and succeed once VIT recovers");
            assertEquals(2, vitProbes.get());
        }
    }

    @Test
    void smoothPacingMustNotLetLowerPriorityPrefillWaiterPreemptHigherPriorityDecodeWaiter()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);

            // Seed P1 with 1,000ms EWMA (rampMs = 800ms -> +2,000 tokens in ~200ms) and 1 RUNNING.
            var seed =
                    p1.tryRegisterSelection("seed", p1.selectionSnapshot(), 10_000L, 1_000L)
                            .value();
            p1.confirmSelection(seed, ignored -> {}, 1L);
            var seedDone = new WorkerStatusResponse();
            seedDone.setAlive(true);
            seedDone.setFinishedTaskInfo(Map.of("seed", finishedTask("seed", 10_000L, 0L, 1_000L)));
            EndpointTestSupport.applyStatus(p1, seedDone).run();

            var active =
                    p1.tryRegisterSelection("active", p1.selectionSnapshot(), 10_000L, 1_000L)
                            .value();
            p1.confirmSelection(active, ignored -> {}, 1L);
            var activeRunning = new WorkerStatusResponse();
            activeRunning.setAlive(true);
            activeRunning.setRunningQueryLen(1);
            activeRunning.setRunningTaskInfo(
                    Map.of("active", runningTask("active", 10_000L, 0L, TaskPhase.RUNNING, 0L)));
            EndpointTestSupport.applyStatus(p1, activeRunning).run();

            // 1. Fill P1's 2,000-token safety floor while Decode is open so lower-priority rLow(20)
            // plans onto P1 and queues inside RouteDispatcher(P1).
            var p1Pending =
                    p1.tryRegisterSelection("p1-pending", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();
            try {
                var rLow = request(config, "r-low-20", 2_000L, 20, null);
                var lowFuture = SchedulerTestServices.entry(f.lifecycle).submit(rLow);
                RequestProtocolTestSupport.awaitCondition(
                        () -> f.dispatcherSize() == 1 && f.decodeWaitersCount() == 0);

                // The dispatched request still owns the only slot, so rHigh parks on Decode
                // without invalidly withdrawing rLow, and rLow must wait behind rHigh.
                var dOcc =
                        decode.tryRegisterSelection(
                                        "d-occ", decode.selectionSnapshot(), 10L, 10L, 50)
                                .value();
                var rHigh = request(config, "r-high-90", 2_000L, 90, null);
                var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(rHigh);
                RequestProtocolTestSupport.awaitCondition(
                        () -> f.decodeWaitersCount() == 1 && f.dispatcherSize() == 1);

                // 3. Release the sole Decode slot: SMOOTH ramp must dispatch rHigh(90), NOT
                // rLow(20)!
                decode.releaseRequest(dOcc);
                RequestProtocolTestSupport.awaitCondition(
                        () -> highFuture.isDone() || lowFuture.isDone());
                assertTrue(
                        highFuture.isDone(),
                        "lower-priority Prefill waiter rLow(20) preempted higher-priority Decode"
                                + " waiter rHigh(90) under SMOOTH pacing");
                assertFalse(
                        lowFuture.isDone(),
                        "rLow(20) must wait behind rHigh(90) for the sole Decode slot");
                assertTrue(highFuture.get(2, TimeUnit.SECONDS).isSuccess());
            } finally {
                p1.releaseRequest(p1Pending);
            }
        }
    }

    @Test
    void cancellingSmoothDriverInPrefillQueueMustNotStarveSamePrefillWaiterInDecodeGate()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(3L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);

            var seed =
                    p1.tryRegisterSelection("seed", p1.selectionSnapshot(), 10_000L, 1_000L)
                            .value();
            p1.confirmSelection(seed, ignored -> {}, 1L);
            var seedDone = new WorkerStatusResponse();
            seedDone.setAlive(true);
            seedDone.setFinishedTaskInfo(Map.of("seed", finishedTask("seed", 10_000L, 0L, 1_000L)));
            EndpointTestSupport.applyStatus(p1, seedDone).run();

            var active =
                    p1.tryRegisterSelection("active", p1.selectionSnapshot(), 10_000L, 1_000L)
                            .value();
            p1.confirmSelection(active, ignored -> {}, 1L);
            var activeRunning = new WorkerStatusResponse();
            activeRunning.setAlive(true);
            activeRunning.setRunningQueryLen(1);
            activeRunning.setRunningTaskInfo(
                    Map.of("active", runningTask("active", 10_000L, 0L, TaskPhase.RUNNING, 0L)));
            EndpointTestSupport.applyStatus(p1, activeRunning).run();

            var blockers = new ArrayList<DecodeEndpoint.RequestRegistration>();
            for (int i = 0; i < 3; i++) {
                blockers.add(
                        decode.tryRegisterSelection(
                                        "d-occ-" + i, decode.selectionSnapshot(), 10L, 10L, 50)
                                .value());
            }

            var s1 = request(config, "s-10", 2_000L, 10, null);
            var s2 = request(config, "s-20", 2_000L, 20, null);
            var s3 = request(config, "s-30", 2_000L, 30, null);
            var f1 = SchedulerTestServices.entry(f.lifecycle).submit(s1);
            RequestProtocolTestSupport.awaitCondition(() -> f.decodeWaitersCount() == 1);
            var f2 = SchedulerTestServices.entry(f.lifecycle).submit(s2);
            RequestProtocolTestSupport.awaitCondition(() -> f.decodeWaitersCount() == 2);
            var f3 = SchedulerTestServices.entry(f.lifecycle).submit(s3);
            RequestProtocolTestSupport.awaitCondition(() -> f.decodeWaitersCount() == 3);

            // Release all 3 Decode slots: s3 dispatches on floor; s2 enters RouteDispatcher(P1)
            // paced behind SMOOTH while s1 awaits ramp either in RouteDispatcher or orderedQueue.
            for (var reg : blockers) decode.releaseRequest(reg);
            assertTrue(f3.get(2, TimeUnit.SECONDS).isSuccess());
            RequestProtocolTestSupport.awaitCondition(
                    () ->
                            f.dispatcherSize() >= 1
                                    && f.dispatcherSize() + f.orderedQueueSize() == 2);

            // Cancel s2 before SMOOTH timer fires: s1 must still wake on ramp instead of starving.
            f.lifecycle.cancel(s2, CancelReason.CLIENT_CANCELLED);
            assertFalse(f2.get(2, TimeUnit.SECONDS).isSuccess());

            var s1Resp =
                    assertDoesNotThrow(
                            () -> f1.get(1_500, TimeUnit.MILLISECONDS),
                            "cancelling the head SMOOTH waiter in RouteDispatcher starved"
                                    + " same-Prefill waiter s1");
            assertTrue(s1Resp.isSuccess());
        }
    }

    @Test
    void oversizedSmoothDriverInPrefillQueueMustNotStarveSmallerSamePrefillWaiterInDecodeGate()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(3L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000, target = 10,000
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var decode = f.decodes.get(0);

            var seed =
                    p1.tryRegisterSelection("seed", p1.selectionSnapshot(), 10_000L, 1_000L)
                            .value();
            p1.confirmSelection(seed, ignored -> {}, 1L);
            var seedDone = new WorkerStatusResponse();
            seedDone.setAlive(true);
            seedDone.setFinishedTaskInfo(Map.of("seed", finishedTask("seed", 10_000L, 0L, 1_000L)));
            EndpointTestSupport.applyStatus(p1, seedDone).run();

            var active =
                    p1.tryRegisterSelection("active", p1.selectionSnapshot(), 10_000L, 1_000L)
                            .value();
            p1.confirmSelection(active, ignored -> {}, 1L);
            var activeRunning = new WorkerStatusResponse();
            activeRunning.setAlive(true);
            activeRunning.setRunningQueryLen(1);
            activeRunning.setRunningTaskInfo(
                    Map.of("active", runningTask("active", 10_000L, 0L, TaskPhase.RUNNING, 0L)));
            EndpointTestSupport.applyStatus(p1, activeRunning).run();

            var blockers = new ArrayList<DecodeEndpoint.RequestRegistration>();
            for (int i = 0; i < 3; i++) {
                blockers.add(
                        decode.tryRegisterSelection(
                                        "d-occ-" + i, decode.selectionSnapshot(), 10L, 10L, 50)
                                .value());
            }

            // Escalating priorities park all 3 on Decode backpressure.
            var fSmall =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "s-small-10", 1_000L, 10, null));
            RequestProtocolTestSupport.awaitCondition(() -> f.decodeWaitersCount() == 1);
            SchedulerTestServices.entry(f.lifecycle)
                    .submit(request(config, "s-huge-20", 9_000L, 20, null));
            RequestProtocolTestSupport.awaitCondition(() -> f.decodeWaitersCount() == 2);
            var fFirst =
                    SchedulerTestServices.entry(f.lifecycle)
                            .submit(request(config, "s-first-30", 2_000L, 30, null));
            RequestProtocolTestSupport.awaitCondition(() -> f.decodeWaitersCount() == 3);

            // Release all 3 Decode slots: sFirst takes 2,000 floor; sHuge (9,000 -> exceeds 10,000
            // target) waits in RouteDispatcher(P1), while sSmall (1,000) fits once ramp reaches
            // 3,000 (~100ms) and must NOT starve behind oversized sHuge!
            for (var reg : blockers) decode.releaseRequest(reg);
            assertTrue(fFirst.get(2, TimeUnit.SECONDS).isSuccess());

            var smallResp =
                    assertDoesNotThrow(
                            () -> fSmall.get(1_500, TimeUnit.MILLISECONDS),
                            "oversized SMOOTH waiter in RouteDispatcher starved smaller"
                                    + " same-Prefill waiter");
            assertTrue(smallResp.isSuccess());
        }
    }

    @Test
    void abortedInflightStage2TaskReleasingPrefillSlotWakesSkippedDecodeGateWaiter()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(2L);

        try (var f = new MultiWorkerFixture(config, 1, 1, null, null)) {
            // Hold a high-priority task mid-dispatch inside assigned selectAndRegister so P1 has
            // inflightDispatches=1 while PrefillEndpoint itself has 0 registered requests.
            var highEntered = new CountDownLatch(1);
            var releaseHigh = new CountDownLatch(1);
            doAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if ("r-high-abort".equals(ctx.getRequestId())) {
                                    highEntered.countDown();
                                    releaseHigh.await(3, TimeUnit.SECONDS);
                                    return SelectionResult.closed();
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

            var rHigh = request(config, "r-high-abort", 500L, 90, null);
            var highFuture = SchedulerTestServices.entry(f.lifecycle).submit(rHigh);
            assertTrue(highEntered.await(2, TimeUnit.SECONDS), "rHigh must enter dispatch");

            // Submit rLow while rHigh occupies P1's sole inflight dispatch slot -> rLow waits in
            // RouteDispatcher(P1).
            var rLow = request(config, "r-low-skipped", 500L, 10, null);
            var lowFuture = SchedulerTestServices.entry(f.lifecycle).submit(rLow);
            RequestProtocolTestSupport.awaitCondition(() -> f.dispatcherSize() == 1);

            // Abort rHigh without ever registering on P1 -> markDispatchFinished releases P1's
            // inflight slot and must wake rLow immediately without waiting 60s.
            f.lifecycle.cancel(rHigh, CancelReason.CLIENT_CANCELLED);
            releaseHigh.countDown();
            assertFalse(highFuture.get(2, TimeUnit.SECONDS).isSuccess());

            var lowResp =
                    assertDoesNotThrow(
                            () -> lowFuture.get(1_500, TimeUnit.MILLISECONDS),
                            "aborting in-flight dispatch that freed Prefill slot must wake"
                                    + " waiting RouteDispatcher entry");
            assertTrue(lowResp.isSuccess());
        }
    }

    @Test
    void singleDecodeWakeWithFullPrefillAndIdlePeerMustNotEjectAllSamePrefillWaitersToStage1()
            throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(1);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(8L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);

        try (var f = new MultiWorkerFixture(config, 2, 1, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var decode = f.decodes.get(0);

            var dStatus = new WorkerStatusResponse();
            dStatus.setAlive(true);
            dStatus.setTotalKvCacheTokens(1_000L);
            dStatus.setAvailableKvCacheTokens(50L);
            EndpointTestSupport.applyStatus(decode, dStatus).run();

            // Park 5 large (800 KV) requests under Decode KV backpressure.
            f.biasCache(p1, 900, p2, 0);
            for (int i = 1; i <= 5; i++) {
                SchedulerTestServices.entry(f.lifecycle)
                        .submit(request(config, "r-p1-large-" + i, 700L, 50, null, 100));
            }
            RequestProtocolTestSupport.awaitCondition(
                    () -> f.decodeWaitersCount() == 5 && f.scheduler.blockedRequestCount() == 5);

            // Occupy ONLY P1 while P2 remains idle and Decode still lacks enough KV for 800-KV
            // requests.
            f.biasCache(p1, 0, p2, 0);
            var p1Occ =
                    p1.tryRegisterSelection("p1-occ", p1.selectionSnapshot(), 500L, 50L).value();
            try {
                Mockito.clearInvocations(f.cache, f.router);

                // Single Decode KV update (50 -> 100 KV, still < 800 KV) with 8 free request
                // slots: ScopeThrottle bounds probes to wakeCap and brakes on BLOCKED without
                // cache-matching waiters.
                dStatus.setAvailableKvCacheTokens(100L);
                EndpointTestSupport.applyStatus(decode, dStatus).run();
                Thread.sleep(100L);

                long planProbes =
                        Mockito.mockingDetails(f.router).getInvocations().stream()
                                .filter(inv -> "choosePrefill".equals(inv.getMethod().getName()))
                                .count();
                long cacheRequeries =
                        Mockito.mockingDetails(f.cache).getInvocations().stream()
                                .filter(
                                        inv ->
                                                "findMatchingEngines"
                                                        .equals(inv.getMethod().getName()))
                                .count();
                int wakeCap =
                        Math.min(
                                Math.max(1, config.getInternalRuntime().getQueuePlannerThreads()),
                                8);
                assertEquals(5, f.scheduler.blockedRequestCount());
                assertTrue(
                        planProbes <= wakeCap && cacheRequeries == 0L,
                        "single Decode wake while P1 is full and Decode KV stays blocked must"
                                + " bound probes by wakeCap="
                                + wakeCap
                                + " with 0 cache requeries; planProbes="
                                + planProbes
                                + ", cacheRequeries="
                                + cacheRequeries);
            } finally {
                p1.releaseRequest(p1Occ);
            }
        }
    }

    @Test
    void selectorPlannedStateRecordedOnPrefillEndpointAndCleanedOnCancel() throws Exception {
        var config = baseConfig();
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(4L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        try (var f = new MultiWorkerFixture(config, 2, 2, null, null)) {
            var p1 = f.prefills.get(0);
            var p2 = f.prefills.get(1);
            var d1 = f.decodes.get(0);
            var d2 = f.decodes.get(1);

            // Seed P1 with slow EWMA + 1 RUNNING + 2,000 pending so r1 waits in RouteDispatcher(P1)
            // holding only Prefill planned compute tokens and zero real Decode occupation.
            var seed =
                    p1.tryRegisterSelection("seed", p1.selectionSnapshot(), 10_000L, 10_000L)
                            .value();
            p1.confirmSelection(seed, ignored -> {}, 1L);
            var seedDone = new WorkerStatusResponse();
            seedDone.setAlive(true);
            seedDone.setFinishedTaskInfo(
                    Map.of("seed", finishedTask("seed", 10_000L, 0L, 10_000L)));
            EndpointTestSupport.applyStatus(p1, seedDone).run();

            var active =
                    p1.tryRegisterSelection("active", p1.selectionSnapshot(), 100L, 10_000L)
                            .value();
            p1.confirmSelection(active, ignored -> {}, 1L);
            var activeRunning = new WorkerStatusResponse();
            activeRunning.setAlive(true);
            activeRunning.setRunningQueryLen(1);
            activeRunning.setRunningTaskInfo(
                    Map.of("active", runningTask("active", 100L, 0L, TaskPhase.RUNNING, 10L)));
            EndpointTestSupport.applyStatus(p1, activeRunning).run();
            var p1Floor =
                    p1.tryRegisterSelection("p1-floor", p1.selectionSnapshot(), 2_000L, 200L)
                            .value();

            try {
                // Bias cache to P1 so r1 queues inside RouteDispatcher(P1).
                f.biasCache(p1, 9_500, p2, 0);
                var r1 = request(config, "r1-planned-state", 10_000L, 50, null, 100);
                var f1 = SchedulerTestServices.entry(f.lifecycle).submit(r1);
                RequestProtocolTestSupport.awaitCondition(
                        () -> f.dispatcherSize() == 1 && f.scheduler.blockedRequestCount() == 1);

                assertEquals(0L, d1.selectionSnapshot().usage().occupiedRequests());
                assertEquals(0L, d2.selectionSnapshot().usage().occupiedRequests());
                assertEquals(500L, p1.plannedComputeTokens());

                // Next request with neutral cache sees P1's planned compute load and spreads to
                // idle P2 immediately.
                f.biasCache(p1, 0, p2, 0);
                var r2 = request(config, "r2-spread-prefill", 500L, 50, null, 50);
                assertTrue(
                        SchedulerTestServices.entry(f.lifecycle)
                                .submit(r2)
                                .get(2, TimeUnit.SECONDS)
                                .isSuccess());
                assertSame(p2, r2.committedRoute().prefillEndpoint());

                // Cancelling r1 must clean up P1's soft planned compute load.
                f.lifecycle.cancel(r1, CancelReason.CLIENT_CANCELLED);
                assertFalse(f1.get(2, TimeUnit.SECONDS).isSuccess());
                RequestProtocolTestSupport.awaitCondition(() -> p1.plannedComputeTokens() == 0L);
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

    private static RequestContext encoderRequest(FlexlbConfig config, String id) {
        var ctx = request(config, id, 100L, 50, null);
        ctx.setPhase(RequestPhase.ENCODER);
        return ctx;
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

    private static void finishPrefill(PrefillEndpoint endpoint, String requestId) {
        var done = new WorkerStatusResponse();
        done.setAlive(true);
        done.setFinishedTaskInfo(Map.of(requestId, finishedTask(requestId, 500L, 0L, 10L)));
        EndpointTestSupport.applyStatus(endpoint, done).run();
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

    private static void finishDecode(DecodeEndpoint endpoint, String requestId) {
        var done = new WorkerStatusResponse();
        done.setAlive(true);
        done.setTotalKvCacheTokens(100_000L);
        done.setAvailableKvCacheTokens(100_000L);
        done.setFinishedTaskInfo(Map.of(requestId, finishedTask(requestId, 500L, 0L, 10L)));
        EndpointTestSupport.applyStatus(endpoint, done).run();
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

    /**
     * Multi-Prefill / multi-Decode real endpoint fixture with optional per-worker group assignment
     * and spyable DecodeStrategy for fine-grained bad-case verification.
     */
    private static final class MultiWorkerFixture implements AutoCloseable {
        final CapacityNotifier notifier = new CapacityNotifier();
        final EndpointRegistry registry = mock(EndpointRegistry.class);
        final CacheAwareService cache = mock(CacheAwareService.class);
        final List<PrefillEndpoint> prefills = new ArrayList<>();
        final List<DecodeEndpoint> decodes = new ArrayList<>();
        final DecodeStrategy decodeStrategy;
        final RequestRouteSelector router;
        final QueuedRequestScheduler scheduler;
        final RequestLifecycle lifecycle;

        MultiWorkerFixture(
                FlexlbConfig config,
                int prefillCount,
                int decodeCount,
                List<String> prefillGroups,
                List<String> decodeGroups) {
            this(
                    config,
                    prefillCount,
                    decodeCount,
                    prefillGroups,
                    decodeGroups,
                    mock(VitStrategy.class),
                    List.of(RoleType.PREFILL, RoleType.DECODE));
        }

        MultiWorkerFixture(
                FlexlbConfig config,
                int prefillCount,
                int decodeCount,
                List<String> prefillGroups,
                List<String> decodeGroups,
                VitStrategy vitStrategy,
                List<RoleType> requiredRoles) {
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
            when(model.requiredRoles()).thenReturn(requiredRoles);
            this.router =
                    spy(
                            new RequestRouteSelector(
                                    registry,
                                    prefillStrategy,
                                    decodeStrategy,
                                    vitStrategy,
                                    mock(EncoderStrategy.class),
                                    model) {
                                @Override
                                public String resolvePolicyGroup(RequestContext context) {
                                    return context.getRoutingGroup();
                                }
                            });
            var runtime =
                    new SchedulerTestServices(
                            new RequestRepository(),
                            registry,
                            mock(DeliveryMetricsReporter.class),
                            mock(RequestSchedulerReporter.class),
                            new EngineRequestCanceller(
                                    mock(org.flexlb.worker.rpc.EngineGrpcClient.class)),
                            service,
                            mock(org.flexlb.worker.rpc.EngineGrpcClient.class));
            this.scheduler =
                    (QueuedRequestScheduler)
                            SchedulerTestSupport.create(
                                    runtime,
                                    service,
                                    mock(DeliveryMetricsReporter.class),
                                    mock(TheoryCacheHitReporter.class),
                                    this.router,
                                    RequestPreemptionTestSupport.mock(),
                                    notifier);
            this.lifecycle = SchedulerTestServices.lifecycle(this.scheduler);
        }

        @Override
        public void close() {
            for (var p : prefills) EndpointTestSupport.closeAndWait(p);
            for (var d : decodes) EndpointTestSupport.closeAndWait(d);
            SchedulerTestSupport.shutdown(SchedulerTestSupport.runtime(scheduler));
        }

        void biasCache(PrefillEndpoint p1, int m1, PrefillEndpoint p2, int m2) {
            var matches = new java.util.HashMap<String, Integer>();
            matches.put(p1.ipPort(), m1);
            matches.put(p1.getStatus().getPhysicalIpPort(), m1);
            matches.put(p2.ipPort(), m2);
            matches.put(p2.getStatus().getPhysicalIpPort(), m2);
            biasCache(matches);
        }

        void biasCache(Map<String, Integer> localMatches) {
            when(cache.findMatchingEngines(any()))
                    .thenReturn(
                            new CacheMatchResult(
                                    HostCacheMatch.fromLocalMatches(localMatches),
                                    CacheMatchSource.LOCAL_SYNC,
                                    0,
                                    1));
        }

        void biasCacheByRequest(Map<String, Map<String, Integer>> perRequestMatches) {
            when(cache.findMatchingEngines(any()))
                    .thenAnswer(
                            inv -> {
                                var query = (org.flexlb.cache.CacheMatchQuery) inv.getArgument(0);
                                var matches =
                                        perRequestMatches.getOrDefault(query.requestId(), Map.of());
                                return new CacheMatchResult(
                                        HostCacheMatch.fromLocalMatches(matches),
                                        CacheMatchSource.LOCAL_SYNC,
                                        0,
                                        1);
                            });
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

        long totalQueuedTokens(PrefillEndpoint endpoint) {
            return endpoint.plannedComputeTokens();
        }
    }

    /**
     * Single-role fixture for PDFUSION (2-stage without Decode) or ENCODER (1-stage).
     */
    private static final class RoleOnlyFixture implements AutoCloseable {
        final CapacityNotifier notifier = new CapacityNotifier();
        final EndpointRegistry registry = mock(EndpointRegistry.class);
        final DecodeStrategy decodeStrategy = mock(DecodeStrategy.class);
        final PrefillEndpoint fusion;
        final EncoderEndpoint encoder;
        final QueuedRequestScheduler scheduler;
        final RequestLifecycle lifecycle;

        RoleOnlyFixture(FlexlbConfig config, RoleType role) {
            var service = mock(ConfigService.class);
            when(service.loadBalanceConfig()).thenReturn(config);
            if (role == RoleType.PDFUSION) {
                var ws =
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.PDFUSION, null, "127.0.0.1", 8080, 8081, null);
                this.fusion =
                        EndpointTestSupport.realPrefill(
                                ws,
                                config,
                                null,
                                new RequestRepository(),
                                mock(DeliveryMetricsReporter.class));
                ReflectionTestUtils.setField(fusion, "capacityNotifier", notifier);
                var alive = new WorkerStatusResponse();
                alive.setAlive(true);
                EndpointTestSupport.applyStatus(fusion, alive).run();
                this.encoder = null;
                when(registry.<PrefillEndpoint>endpoints(RoleType.PDFUSION, null))
                        .thenReturn(List.of(fusion));
                when(registry.getEndpoint(RoleType.PDFUSION, fusion.ipPort())).thenReturn(fusion);
            } else {
                var ws =
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.ENCODER, null, "127.0.0.1", 8080, 8081, null);
                this.encoder = new EncoderEndpoint(ws, notifier);
                ws.lock.lock();
                try {
                    WorkerStatusTestSupport.recordSuccessfulPoll(ws, true);
                } finally {
                    ws.lock.unlock();
                }
                this.fusion = null;
                when(registry.<EncoderEndpoint>endpoints(RoleType.ENCODER, null))
                        .thenReturn(List.of(encoder));
                when(registry.getEndpoint(RoleType.ENCODER, encoder.ipPort())).thenReturn(encoder);
            }

            var prefillStrategy =
                    new CostBasedPrefillStrategy(
                            service,
                            registry,
                            mock(CacheAwareService.class),
                            mock(CacheMetricsReporter.class));
            var encoderStrategy = new EncoderStrategy(service, registry);
            var model = mock(ModelMetaConfig.class);
            when(model.requiredRoles()).thenReturn(List.of(role));
            var router =
                    new RequestRouteSelector(
                            registry,
                            prefillStrategy,
                            decodeStrategy,
                            mock(VitStrategy.class),
                            encoderStrategy,
                            model);
            var runtime =
                    new SchedulerTestServices(
                            new RequestRepository(),
                            registry,
                            mock(DeliveryMetricsReporter.class),
                            mock(RequestSchedulerReporter.class),
                            new EngineRequestCanceller(
                                    mock(org.flexlb.worker.rpc.EngineGrpcClient.class)),
                            service,
                            mock(org.flexlb.worker.rpc.EngineGrpcClient.class));
            this.scheduler =
                    (QueuedRequestScheduler)
                            SchedulerTestSupport.create(
                                    runtime,
                                    service,
                                    mock(DeliveryMetricsReporter.class),
                                    mock(TheoryCacheHitReporter.class),
                                    router,
                                    RequestPreemptionTestSupport.mock(),
                                    notifier);
            this.lifecycle = SchedulerTestServices.lifecycle(this.scheduler);
        }

        @Override
        public void close() {
            if (fusion != null) EndpointTestSupport.closeAndWait(fusion);
            if (encoder != null) EndpointTestSupport.closeAndWait(encoder);
            SchedulerTestSupport.shutdown(SchedulerTestSupport.runtime(scheduler));
        }
    }
}
