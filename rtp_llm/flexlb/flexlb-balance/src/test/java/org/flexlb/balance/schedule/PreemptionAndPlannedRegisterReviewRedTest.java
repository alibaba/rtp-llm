package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.strategy.CostBasedPrefillStrategy;
import org.flexlb.balance.strategy.DecodeStrategy;
import org.flexlb.balance.strategy.EncoderStrategy;
import org.flexlb.balance.strategy.PrefillSelectionStrategy;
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
import org.flexlb.config.scheduler.PreemptionStage;
import org.flexlb.config.service.ModelMetaConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.CapacityKey;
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

import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Deterministic tests verifying planless Decode dispatch, real-capacity preemption planning, and
 * preemption null-acquired recovery semantics across RouteDispatcher and the main queue.
 */
class PreemptionAndPlannedRegisterReviewRedTest {
    @Test
    void decodePreemptionTryAcquireGrantsFreedRealSlotImmediately() {
        var config = SchedulingTestConfig.newConfig();
        config.queueScheduler().getOrdering().getPriority().setEnabled(true);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        var decode =
                EndpointTestSupport.decode(
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.DECODE, "groupA", "10.0.0.1", 8080, 8081, null),
                        config);
        var alive = new WorkerStatusResponse();
        alive.setAlive(true);
        alive.setTotalKvCacheTokens(100_000L);
        alive.setAvailableKvCacheTokens(100_000L);
        EndpointTestSupport.applyStatus(decode, alive).run();

        var lowReg =
                decode.tryRegisterSelection(
                                "r-low-running", decode.selectionSnapshot(), 10L, 10L, 10)
                        .value();
        var wait =
                decode.createResourceWait(
                        () -> "r-high-preempt",
                        1L,
                        90,
                        System.currentTimeMillis() + 5_000L,
                        10L,
                        10L);
        assertTrue(decode.registerResourceWait(wait));
        assertTrue(decode.releaseRequest(lowReg));

        decode.tryAcquire(wait);

        assertTrue(wait.result().toCompletableFuture().isDone());
        assertNotNull(wait.result().toCompletableFuture().join());
        EndpointTestSupport.closeAndWait(decode);
    }

    @Test
    void
            assignedPrefillDispatchSkipsFullOrProtectedDecodeAndSelectsPeerWithoutRollingBackPrefill() {
        var config = SchedulingTestConfig.newConfig();
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(4);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        var prefill =
                spy(
                        EndpointTestSupport.realPrefill(
                                WorkerStatusTestSupport.createDiscovered(
                                        RoleType.PREFILL, "groupA", "10.0.0.10", 8080, 8081, null),
                                config,
                                null,
                                new RequestRepository(),
                                mock(DeliveryMetricsReporter.class)));
        var d1 =
                EndpointTestSupport.decode(
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.DECODE, "groupA", "10.0.0.11", 8080, 8081, null),
                        config);
        var d2 =
                EndpointTestSupport.decode(
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.DECODE, "groupA", "10.0.0.12", 8080, 8081, null),
                        config);

        var pAlive = new WorkerStatusResponse();
        pAlive.setAlive(true);
        EndpointTestSupport.applyStatus(prefill, pAlive).run();
        var dAlive = new WorkerStatusResponse();
        dAlive.setAlive(true);
        dAlive.setTotalKvCacheTokens(100_000L);
        dAlive.setAvailableKvCacheTokens(100_000L);
        EndpointTestSupport.applyStatus(d1, dAlive).run();
        EndpointTestSupport.applyStatus(d2, dAlive).run();

        var registry = mock(EndpointRegistry.class);
        when(registry.<PrefillEndpoint>endpoints(RoleType.PREFILL, null))
                .thenReturn(List.of(prefill));
        when(registry.<DecodeEndpoint>endpoints(RoleType.DECODE, null)).thenReturn(List.of(d1, d2));
        when(registry.getEndpoint(RoleType.PREFILL, prefill.ipPort())).thenReturn(prefill);
        when(registry.getEndpoint(RoleType.DECODE, d1.ipPort())).thenReturn(d1);
        when(registry.getEndpoint(RoleType.DECODE, d2.ipPort())).thenReturn(d2);

        var service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        var cache = mock(CacheAwareService.class);
        when(cache.findMatchingEngines(any()))
                .thenReturn(
                        new CacheMatchResult(
                                HostCacheMatch.fromLocalMatches(Map.of()),
                                CacheMatchSource.LOCAL_SYNC,
                                0,
                                1));
        var prefillStrategy =
                new CostBasedPrefillStrategy(
                        service, registry, cache, mock(CacheMetricsReporter.class));
        var decodeStrategy = new DecodeStrategy(service, registry);
        var model = mock(ModelMetaConfig.class);
        when(model.requiredRoles()).thenReturn(List.of(RoleType.DECODE, RoleType.PREFILL));
        var router =
                new RequestRouteSelector(
                        registry,
                        prefillStrategy,
                        decodeStrategy,
                        mock(VitStrategy.class),
                        mock(EncoderStrategy.class),
                        model);

        var ctx = new RequestContext(config);
        ctx.setRequest(
                Request.builder()
                        .requestId("r-assigned-p1")
                        .seqLen(100L)
                        .blockSize(1L)
                        .maxNewTokens(0)
                        .build());
        ctx.setSchedulingMetadata(SchedulingMetadata.of(50, null, Long.MAX_VALUE, 50));

        var chosen = router.choosePrefill(ctx, "groupA");
        assertEquals(SelectionResult.Status.SUCCESS, chosen.status());

        // Saturate d1 with a higher-priority preemption protection wait while d2 remains free.
        var highWait =
                d1.createResourceWait(
                        () -> "r-high-protect",
                        1L,
                        90,
                        System.currentTimeMillis() + 5_000L,
                        10L,
                        10L);
        assertTrue(d1.registerResourceWait(highWait));
        try {
            var routed = router.selectAndRegister(ctx, "groupA", chosen.value());
            assertEquals(SelectionResult.Status.SUCCESS, routed.status());
            assertSame(prefill, routed.value().prefillEndpoint());
            assertSame(d2, routed.value().decodeEndpoint());
            verify(prefill, never()).rollbackSelection(any());
            routed.value().prefillEndpoint().releaseRequest(routed.value().prefillRegistration());
            routed.value().decodeEndpoint().releaseRequest(routed.value().decodeRegistration());
        } finally {
            d1.removeResourceWait(highWait);
            EndpointTestSupport.closeAndWait(prefill);
            EndpointTestSupport.closeAndWait(d1);
            EndpointTestSupport.closeAndWait(d2);
        }
    }

    @Test
    void decodePreemptionPlannerDoesNotPreemptRunningRequestWhenRealCapacityIsFree() {
        var config = SchedulingTestConfig.newConfig();
        SchedulingTestConfig.usePriorityQueue(config);
        SchedulingTestConfig.allowVictim(config, PreemptionStage.DECODE_ENGINE_OWNED);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(2L);

        var endpoint =
                EndpointTestSupport.decode(
                        EndpointTestSupport.workerStatus(RoleType.DECODE, "127.0.0.1", 8000, 8001),
                        config);
        var status = new WorkerStatusResponse();
        status.setTotalKvCacheTokens(100_000L);
        status.setAvailableKvCacheTokens(100_000L);
        status.setRunningTaskInfo(Map.of());
        EndpointTestSupport.applyStatus(endpoint, status).run();

        // Real occupancy is 1 / 2 (1 real slot is still free).
        var runningReg =
                endpoint.tryRegisterSelection("running-1", endpoint.selectionSnapshot(), 10, 10, 20)
                        .value();
        assertNotNull(runningReg);
        var task = new TaskInfo();
        task.setRequestId("running-1");
        task.setInputLength(10L);
        task.setPhase(TaskPhase.RUNNING);
        status.setRunningTaskInfo(Map.of("running-1", task));
        EndpointTestSupport.applyStatus(endpoint, status).run();

        var repository = mock(RequestRepository.class);
        var runningOwner = mock(RequestLifecycle.class);
        var running = mock(RequestContext.class);
        var runningRoute = mock(RequestRoute.class);
        when(running.committedRoute()).thenReturn(runningRoute);
        when(runningRoute.decodeEndpoint()).thenReturn(endpoint);
        when(runningRoute.decodeRegistration()).thenReturn(runningReg);
        doReturn(running).when(repository).findActive("running-1");
        doReturn(runningOwner).when(repository).ownerOf(running);

        var request = RequestProtocolTestSupport.context(config, 99101L);
        request.setSchedulingMetadata(SchedulingMetadata.of(90, null, Long.MAX_VALUE, 50));
        var selection = RequestProtocolTestSupport.admissionHandle(request);
        var preemption =
                new DefaultRequestPreemption(
                        repository,
                        mock(RequestSchedulerReporter.class),
                        SchedulingTestConfig.configService(config),
                        new DecodePreemptionPlanner());

        try {
            boolean started = preemption.start(selection, endpoint, acquired -> {});

            verify(runningOwner, never()).cancel(running, CancelReason.PRIORITY_PREEMPTED);
            assertFalse(started);
        } finally {
            preemption.stopAdmission();
            for (var work : preemption.pendingWork()) work.action().run();
            preemption.close();
            EndpointTestSupport.closeAndWait(endpoint);
            RequestProtocolTestSupport.close(SchedulerTestSupport.ownerOf(request));
        }
    }

    @Test
    void decodePreemptionPlannerPreemptsSoleRunningLowerPriorityRequestWhenRealCapacityFull() {
        var config = SchedulingTestConfig.newConfig();
        SchedulingTestConfig.usePriorityQueue(config);
        SchedulingTestConfig.allowVictim(config, PreemptionStage.DECODE_ENGINE_OWNED);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        var endpoint =
                EndpointTestSupport.decode(
                        EndpointTestSupport.workerStatus(RoleType.DECODE, "127.0.0.1", 8002, 8003),
                        config);
        var status = new WorkerStatusResponse();
        status.setTotalKvCacheTokens(100_000L);
        status.setAvailableKvCacheTokens(100_000L);
        status.setRunningTaskInfo(Map.of());
        EndpointTestSupport.applyStatus(endpoint, status).run();

        var runningReg =
                endpoint.tryRegisterSelection(
                                "running-sole", endpoint.selectionSnapshot(), 10, 10, 20)
                        .value();
        assertNotNull(runningReg);
        var task = new TaskInfo();
        task.setRequestId("running-sole");
        task.setInputLength(10L);
        task.setPhase(TaskPhase.RUNNING);
        status.setRunningTaskInfo(Map.of("running-sole", task));
        EndpointTestSupport.applyStatus(endpoint, status).run();

        var repository = mock(RequestRepository.class);
        var runningOwner = mock(RequestLifecycle.class);
        var running = mock(RequestContext.class);
        var runningRoute = mock(RequestRoute.class);
        when(running.committedRoute()).thenReturn(runningRoute);
        when(runningRoute.decodeEndpoint()).thenReturn(endpoint);
        when(runningRoute.decodeRegistration()).thenReturn(runningReg);
        doReturn(running).when(repository).findActive("running-sole");
        doReturn(runningOwner).when(repository).ownerOf(running);

        var request = RequestProtocolTestSupport.context(config, 99102L);
        request.setSchedulingMetadata(SchedulingMetadata.of(90, null, Long.MAX_VALUE, 50));
        var selection = RequestProtocolTestSupport.admissionHandle(request);
        var preemption =
                new DefaultRequestPreemption(
                        repository,
                        mock(RequestSchedulerReporter.class),
                        SchedulingTestConfig.configService(config),
                        new DecodePreemptionPlanner());

        try {
            assertTrue(preemption.start(selection, endpoint, acquired -> {}));
            verify(runningOwner).cancel(running, CancelReason.PRIORITY_PREEMPTED);
        } finally {
            preemption.stopAdmission();
            for (var work : preemption.pendingWork()) work.action().run();
            preemption.close();
            EndpointTestSupport.closeAndWait(endpoint);
            RequestProtocolTestSupport.close(SchedulerTestSupport.ownerOf(request));
        }
    }

    @Test
    void preemptionResumeWithNullAcquiredFromStage1ReturnsToMainQueueInsteadOfBypassingDispatcher()
            throws Exception {
        var config = SchedulingTestConfig.newConfig();
        SchedulingTestConfig.usePriorityQueue(config);
        SchedulingTestConfig.allowVictim(config, PreemptionStage.DECODE_ENGINE_OWNED);
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);

        var service = SchedulingTestConfig.configService(config);
        var registry = mock(EndpointRegistry.class);
        var decode =
                EndpointTestSupport.decode(
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.DECODE, "groupA", "10.0.0.21", 8080, 8081, null),
                        config);
        var alive = new WorkerStatusResponse();
        alive.setAlive(true);
        alive.setTotalKvCacheTokens(100_000L);
        alive.setAvailableKvCacheTokens(100_000L);
        EndpointTestSupport.applyStatus(decode, alive).run();

        var router = mock(RequestRouteSelector.class);
        when(router.usesDispatcher(any())).thenReturn(true);
        when(router.resolvePolicyGroup(any())).thenReturn("groupA");
        var blocker = CapacityKey.exact(RoleType.DECODE, "groupA", decode.ipPort());
        when(router.blockedEndpoint(blocker)).thenReturn(decode);
        when(router.choosePrefill(any(), any())).thenReturn(SelectionResult.blocked(blocker));
        when(router.selectAndRegister(any(), any())).thenReturn(SelectionResult.blocked(blocker));

        var capturedHandler = new AtomicReference<Consumer<RoleSelection>>();
        var preemptionStarted = new CountDownLatch(1);
        var preemption = mock(RequestPreemption.class);
        when(preemption.pendingWork()).thenReturn(List.of());
        when(preemption.isIdle()).thenReturn(true);
        doAnswer(
                        inv -> {
                            capturedHandler.set(inv.getArgument(2));
                            preemptionStarted.countDown();
                            return true;
                        })
                .when(preemption)
                .start(any(), any(), any());

        var runtime =
                new SchedulerTestServices(
                        new RequestRepository(),
                        registry,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        new EngineRequestCanceller(mock(EngineGrpcClient.class)),
                        service,
                        mock(EngineGrpcClient.class));
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                runtime,
                                service,
                                mock(DeliveryMetricsReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                preemption,
                                new CapacityNotifier());
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        try {
            var ctx = new RequestContext(config);
            ctx.setRequest(
                    Request.builder()
                            .requestId("r-resume-null")
                            .seqLen(100L)
                            .blockSize(1L)
                            .maxNewTokens(0)
                            .build());
            ctx.setSchedulingMetadata(SchedulingMetadata.of(90, null, Long.MAX_VALUE, 50));
            SchedulerTestServices.entry(lifecycle).submit(ctx);

            assertTrue(
                    preemptionStarted.await(2, TimeUnit.SECONDS),
                    "request must reach preemption.start");
            assertNotNull(capturedHandler.get());

            capturedHandler.get().accept(null);

            verify(router, never()).selectAndRegister(any(), any());
        } finally {
            scheduler.close();
            RequestProtocolTestSupport.close(lifecycle);
            EndpointTestSupport.closeAndWait(decode);
        }
    }

    @Test
    void preemptionNullAcquiredReturnsToMainQueueAndRechoosesPrefillAcrossTtlModes()
            throws Exception {
        // Under single wait index (Plan A), acquired == null always returns to OrderedRequestQueue
        // and re-runs choosePrefill cleanly regardless of assignmentTtlMs.
        verifyNullAcquiredReturnToMainQueue(-1L, 0L);
        verifyNullAcquiredReturnToMainQueue(20L, 40L);
    }

    private static void verifyNullAcquiredReturnToMainQueue(
            long assignmentTtlMs, long sleepBeforeNullMs) throws Exception {
        var config = SchedulingTestConfig.newConfig();
        SchedulingTestConfig.usePriorityQueue(config);
        SchedulingTestConfig.allowVictim(config, PreemptionStage.DECODE_ENGINE_OWNED);
        config.queueScheduler().setCapacityCheckIntervalMs(60_000L);
        config.queueScheduler().getPrefillDispatch().setAssignmentTtlMs(assignmentTtlMs);

        var service = SchedulingTestConfig.configService(config);
        var registry = mock(EndpointRegistry.class);
        var notifier = new CapacityNotifier();
        var prefill =
                EndpointTestSupport.realPrefill(
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.PREFILL, "groupA", "10.0.0.30", 8080, 8081, null),
                        config,
                        null,
                        new RequestRepository(),
                        mock(DeliveryMetricsReporter.class));
        var pAlive = new WorkerStatusResponse();
        pAlive.setAlive(true);
        EndpointTestSupport.applyStatus(prefill, pAlive).run();

        var decode =
                EndpointTestSupport.decode(
                        WorkerStatusTestSupport.createDiscovered(
                                RoleType.DECODE, "groupA", "10.0.0.31", 8080, 8081, null),
                        config);
        var dAlive = new WorkerStatusResponse();
        dAlive.setAlive(true);
        dAlive.setTotalKvCacheTokens(100_000L);
        dAlive.setAvailableKvCacheTokens(100_000L);
        EndpointTestSupport.applyStatus(decode, dAlive).run();

        var blocker = CapacityKey.exact(RoleType.DECODE, "groupA", decode.ipPort());
        var chooseCalls = new AtomicInteger();
        var secondChoose = new CountDownLatch(1);
        var router = mock(RequestRouteSelector.class);
        when(router.usesDispatcher(any())).thenReturn(true);
        when(router.resolvePolicyGroup(any())).thenReturn("groupA");
        when(router.blockedEndpoint(blocker)).thenReturn(decode);
        doAnswer(
                        inv -> {
                            int count = chooseCalls.incrementAndGet();
                            if (count >= 2) secondChoose.countDown();
                            var snap = prefill.selectionSnapshot();
                            var sel =
                                    new PrefillSelectionStrategy.Selection(
                                            prefill.ipPort(),
                                            snap.generationId(),
                                            100L,
                                            0L,
                                            0L,
                                            0L,
                                            "MIN_PREFILL_COST",
                                            prefill,
                                            null,
                                            snap);
                            return SelectionResult.success(
                                    new PrefillSelectionStrategy.Assignment(
                                            RoleType.PREFILL,
                                            "groupA",
                                            "groupA",
                                            sel,
                                            System.nanoTime()));
                        })
                .when(router)
                .choosePrefill(any(), any());
        doAnswer(inv -> SelectionResult.blocked(blocker))
                .when(router)
                .selectAndRegister(any(), any(), any(PrefillSelectionStrategy.Assignment.class));

        var capturedHandler = new AtomicReference<Consumer<RoleSelection>>();
        var preemptionStarted = new CountDownLatch(1);
        var preemption = mock(RequestPreemption.class);
        when(preemption.pendingWork()).thenReturn(List.of());
        when(preemption.isIdle()).thenReturn(true);
        doAnswer(
                        inv -> {
                            if (capturedHandler.compareAndSet(null, inv.getArgument(2))) {
                                preemptionStarted.countDown();
                                return true;
                            }
                            return false;
                        })
                .when(preemption)
                .start(any(), any(), any());

        var runtime =
                new SchedulerTestServices(
                        new RequestRepository(),
                        registry,
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        new EngineRequestCanceller(mock(EngineGrpcClient.class)),
                        service,
                        mock(EngineGrpcClient.class));
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                runtime,
                                service,
                                mock(DeliveryMetricsReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                preemption,
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        try {
            var ctx = new RequestContext(config);
            ctx.setRequest(
                    Request.builder()
                            .requestId("r-ttl-" + assignmentTtlMs)
                            .seqLen(100L)
                            .blockSize(1L)
                            .maxNewTokens(0)
                            .build());
            ctx.setSchedulingMetadata(SchedulingMetadata.of(90, null, Long.MAX_VALUE, 50));
            SchedulerTestServices.entry(lifecycle).submit(ctx);

            assertTrue(preemptionStarted.await(2, TimeUnit.SECONDS));
            assertEquals(1, chooseCalls.get());
            if (sleepBeforeNullMs > 0L) Thread.sleep(sleepBeforeNullMs);

            capturedHandler.get().accept(null);

            assertTrue(secondChoose.await(2, TimeUnit.SECONDS));
            assertTrue(chooseCalls.get() >= 2);
        } finally {
            scheduler.close();
            RequestProtocolTestSupport.close(lifecycle);
            EndpointTestSupport.closeAndWait(prefill);
            EndpointTestSupport.closeAndWait(decode);
        }
    }
}
