package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.queue.OrderedRequestQueue;
import org.flexlb.balance.queue.RouteDispatcher;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.strategy.DecodeStrategy;
import org.flexlb.balance.strategy.PrefillSelectionStrategy;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.RoleSelection;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.scheduler.PreemptionConfig;
import org.flexlb.config.scheduler.PreemptionStage;
import org.flexlb.config.scheduler.PrefillDispatchConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.CapacityKey;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.DecodeResources;
import org.flexlb.worker.endpoint.EncoderEndpoint;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.EndpointTestSupport;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.RequestEventType;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.endpoint.WorkerRequestEvent;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.flexlb.worker.status.ServerStatus;
import org.flexlb.worker.status.TaskInfo;
import org.flexlb.worker.status.TaskPhase;
import org.flexlb.worker.status.WorkerStatusResponse;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BiConsumer;
import java.util.function.Consumer;

import static org.flexlb.worker.status.WorkerStatusTestSupport.createDiscovered;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.clearInvocations;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.mockingDetails;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Deterministic regression tests covering all three tracks of the unified redesign:
 * multi-dimensional Decode availability, ScopeGate single-flight feedback pumping,
 * multi-role ENCODER + PREFILL independent commit/tracking, and boundary self-closure.
 */
class UnifiedRedesignRegressionTest {
    // ==================== Track 1: Decode multi-dimensional availability ====================

    @Test
    void decodeRunningStreamSizeLimitsRunningStreamsWhileKvAndEngineRequestsAreDisabled() {
        var config = new FlexlbConfig();
        var decodeCfg = config.getRouter().getRoles().getDecode();
        decodeCfg.getCostEstimator().setExpression("running_size / max_running_size");
        decodeCfg.getAvailability().setMaxKvUsagePercent(-1L);
        decodeCfg.getAvailability().setMaxEngineRequests(-1L);
        decodeCfg.getAvailability().setMaxRunningStreamSize(2L);

        var status = createDiscovered(RoleType.DECODE, "groupA", "10.0.1.1", 8000, 8001, null);
        var endpoint =
                EndpointTestSupport.decode(
                        status, DecodeResources.AdmissionCapacity.fromConfig(config));
        try {
            var tRun = task("run-1", TaskPhase.RUNNING, 50L);
            var tWait1 = task("wait-1", TaskPhase.KV_ALLOCATED, 50L);
            var tWait2 = task("wait-2", TaskPhase.KV_ALLOCATED, 50L);
            var report = new WorkerStatusResponse();
            report.setAlive(true);
            report.setTotalKvCacheTokens(100L);
            report.setAvailableKvCacheTokens(0L);
            report.setRunningQueryLen(1);
            report.setWaitingQueryLen(5);
            report.setRunningTaskInfo(Map.of("run-1", tRun, "wait-1", tWait1, "wait-2", tWait2));
            EndpointTestSupport.applyStatus(endpoint, report).run();

            var snap = endpoint.selectionSnapshot();
            assertEquals(6L, snap.usage().occupiedRequests());
            assertEquals(1L, snap.usage().occupiedRunningRequests());
            assertEquals(2L, snap.admissionCapacity().effectiveMaxRunningSize());
            assertFalse(snap.admissionCapacity().hasKvLimit());
            assertFalse(snap.admissionCapacity().hasRequestLimit());
            assertTrue(snap.admissionCapacity().hasRunningStreamLimit());

            var reg1 = endpoint.tryRegisterSelection("incoming-1", snap, 5_000L, 10_000L, 50);
            assertEquals(WorkerEndpoint.RegistrationStatus.REGISTERED, reg1.status());
            assertEquals(2L, endpoint.selectionSnapshot().usage().occupiedRunningRequests());

            var reg2 =
                    endpoint.tryRegisterSelection(
                            "incoming-2", endpoint.selectionSnapshot(), 10L, 10L, 50);
            assertEquals(WorkerEndpoint.RegistrationStatus.CAPACITY_FULL, reg2.status());

            var configService = mock(ConfigService.class);
            when(configService.loadBalanceConfig()).thenReturn(config);
            var endpoints = mock(EndpointRegistry.class);
            when(endpoints.<DecodeEndpoint>endpoints(RoleType.DECODE, null))
                    .thenReturn(List.of(endpoint));
            when(endpoints.getEndpoint(RoleType.DECODE, endpoint.ipPort())).thenReturn(endpoint);
            var strategy = new DecodeStrategy(configService, endpoints);
            endpoint.releaseRequest(reg1.value());
            var ctx = request(config, "oversized-kv-ok", 50, "groupA", 5_000L, 5_000);
            var selected = strategy.selectAndRegister(ctx, "groupA");
            assertEquals(SelectionResult.Status.SUCCESS, selected.status());
            selected.value().rollback();
        } finally {
            EndpointTestSupport.closeAndWait(endpoint);
        }
    }

    @Test
    void decodePreemptionPlannerSkipsAcceptedNotRunningWhenFreeingRunningStreamSlots() {
        var capacity = new DecodeResources.AdmissionCapacity(-1L, -1L, 1L);
        var status = createDiscovered(RoleType.DECODE, "groupA", "10.0.1.2", 8000, 8001, null);
        var usage = new DecodeResources.CapacityUsage(2L, 1L, 1_000L, 1_000L, 0L, 0L);
        var snap =
                new DecodeEndpoint.SelectionSnapshot(
                        "10.0.1.2:8000",
                        status.getGenerationId(),
                        status.topologySnapshot(),
                        1L,
                        usage,
                        capacity);

        var waitingLow =
                new DecodeResources.DecodeRequestView(
                        "wait-p10",
                        10,
                        100L,
                        100L,
                        org.flexlb.worker.status.DecodeTaskPhase.ACCEPTED_NOT_RUNNING,
                        new DecodeEndpoint.RequestRegistration(
                                status.getGenerationId(), "wait-p10"));
        var runningMid =
                new DecodeResources.DecodeRequestView(
                        "run-p30",
                        30,
                        100L,
                        100L,
                        org.flexlb.worker.status.DecodeTaskPhase.RUNNING,
                        new DecodeEndpoint.RequestRegistration(
                                status.getGenerationId(), "run-p30"));
        var resourceSnap =
                new DecodeResources.ResourceSnapshot(
                        snap, Map.of("wait-p10", waitingLow, "run-p30", runningMid));

        var preemptionConfig = new PreemptionConfig();
        preemptionConfig.setAllowedPreemptionStages(Set.of(PreemptionStage.DECODE_ENGINE_OWNED));
        var req = Request.builder().requestId("incoming-p90").seqLen(100L).blockSize(1L).build();
        var failures = new java.util.HashMap<String, String>();

        var decision =
                new DecodePreemptionPlanner()
                        .planDecode(req, 90, capacity, resourceSnap, preemptionConfig, failures);
        assertEquals(
                DecodePreemptionPlanner.DecodePreemptionPlan.CASE_SLOT,
                decision.preemptionReason());
        assertNotNull(decision.proposal());
        assertEquals(
                List.of("run-p30"),
                decision.proposal().requestsToPreempt().stream()
                        .map(DecodeResources.DecodeRequestView::requestId)
                        .toList());
    }

    // ==================== Track 1: ScopeThrottle invariants ====================

    @Test
    void scopeGatePeriodicCheckProbesAtMostOneWaiterWithoutThunderingHerd() throws Exception {
        var config = priorityQueueConfig(40L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new NoopPreemption();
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
        var probes = new AtomicInteger();
        var inFlightProbes = new AtomicInteger();
        var maxConcurrentProbes = new AtomicInteger();
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(null);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv -> {
                                int current = inFlightProbes.incrementAndGet();
                                maxConcurrentProbes.accumulateAndGet(current, Math::max);
                                probes.incrementAndGet();
                                Thread.sleep(15L);
                                inFlightProbes.decrementAndGet();
                                return SelectionResult.blocked(
                                        new CapacityKey(RoleType.DECODE, "groupA", null));
                            });

            for (int i = 0; i < 20; i++) {
                SchedulerTestServices.entry(lifecycle)
                        .submit(request(config, "r-herd-" + i, 50, "groupA", 100L, 0));
            }
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.size() == 20
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            int beforePeriodic = probes.get();
            maxConcurrentProbes.set(0);
            Thread.sleep(130L);
            int delta = probes.get() - beforePeriodic;
            assertTrue(
                    delta >= 1 && delta <= 4,
                    "periodic ticks over 130ms must only send single-flight probes, observed="
                            + delta);
            assertEquals(
                    1,
                    maxConcurrentProbes.get(),
                    "periodic ScopeThrottle probes must emit budget=1 per tick without herding");
        } finally {
            SchedulerTestSupport.shutdown(SchedulerTestSupport.runtime(lifecycle));
        }
    }

    @Test
    void scopeThrottleMultiSlotReleaseDispatchesInParallelUpToWakeCap() throws Exception {
        var config = priorityQueueConfig(60_000L);
        ReflectionTestUtils.setField(config.getInternalRuntime(), "queuePlannerThreads", 8);
        config.queueScheduler().getPrefillDispatch().setDecisionBatchSize(8);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(32);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(8L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var p1 = prefillEndpoint(config, notifier, "10.0.21.1", 8001, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.21.2", 8002, "groupA");
        var router = mock(RequestRouteSelector.class);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                new NoopPreemption(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var decodeOpen = new AtomicBoolean(false);
        var concurrent = new AtomicInteger();
        var peakConcurrent = new AtomicInteger();
        var waveJoined = new CountDownLatch(4);
        var blockers = new ArrayList<DecodeEndpoint.RequestRegistration>();
        try {
            for (int i = 0; i < 8; i++) {
                blockers.add(
                        d1.tryRegisterSelection(
                                        "burst-occ-" + i, d1.selectionSnapshot(), 0L, 0L, 50)
                                .value());
            }
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv ->
                                    SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime())));
            when(router.selectAndRegister(
                            any(RequestContext.class),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if (!decodeOpen.get()) {
                                    return SelectionResult.blocked(
                                            new CapacityKey(
                                                    RoleType.DECODE, "groupA", d1.ipPort()));
                                }
                                int now = concurrent.incrementAndGet();
                                peakConcurrent.accumulateAndGet(now, Math::max);
                                waveJoined.countDown();
                                waveJoined.await(1, TimeUnit.SECONDS);
                                try {
                                    return tryCommitableRoute(ctx, p1, d1, "groupA");
                                } finally {
                                    concurrent.decrementAndGet();
                                }
                            });

            var futures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 0; i < 20; i++) {
                futures.add(
                        SchedulerTestServices.entry(lifecycle)
                                .submit(request(config, "r-burst-" + i, 50, "groupA", 100L, 0)));
            }
            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(scheduler, "dispatcher");
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return dispatcher.size() + orderedQueue.size() == 20
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            decodeOpen.set(true);
            for (var reg : blockers) d1.releaseRequest(reg);

            RequestProtocolTestSupport.awaitCondition(
                    () -> futures.stream().filter(CompletableFuture::isDone).count() == 8L);
            int peak = peakConcurrent.get();
            assertTrue(
                    peak > 1 && peak <= 8,
                    "releasing 8 Decode slots with 20 parked waiters must dispatch >1 and"
                            + " <=wakeCap(8) in parallel; peakConcurrent="
                            + peak);
        } finally {
            for (var reg : blockers) d1.releaseRequest(reg);
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void scopeThrottleFreeSlotsZeroKvBoundsProbesToWakeCapAndBrakes() throws Exception {
        var config = priorityQueueConfig(60_000L);
        ReflectionTestUtils.setField(config.getInternalRuntime(), "queuePlannerThreads", 8);
        config.queueScheduler().getPrefillDispatch().setDecisionBatchSize(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(20L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var d1 = decodeEndpoint(config, notifier, "10.0.22.2", 8002, "groupA");
        var zeroKv = new WorkerStatusResponse();
        zeroKv.setAlive(true);
        zeroKv.setTotalKvCacheTokens(1_000L);
        zeroKv.setAvailableKvCacheTokens(0L);
        EndpointTestSupport.applyStatus(d1, zeroKv).run();

        var router = mock(RequestRouteSelector.class);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                new NoopPreemption(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var probes = new AtomicInteger();
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv -> {
                                probes.incrementAndGet();
                                return SelectionResult.blocked(
                                        new CapacityKey(RoleType.DECODE, "groupA", d1.ipPort()));
                            });

            for (int i = 0; i < 20; i++) {
                SchedulerTestServices.entry(lifecycle)
                        .submit(request(config, "r-zerokv-" + i, 50, "groupA", 500L, 0));
            }
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.size() == 20
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            probes.set(0);
            notifier.notifyChanged(d1);
            RequestProtocolTestSupport.awaitCondition(() -> probes.get() >= 1);
            Thread.sleep(80L);
            int afterWave = probes.get();
            assertEquals(
                    1,
                    afterWave,
                    "20 free slots with 0 available KV must emit at most 1 single-probe wake"
                            + " (not wakeCap=8) and brake; observed="
                            + afterWave);
            Thread.sleep(80L);
            assertEquals(
                    afterWave,
                    probes.get(),
                    "after BLOCKED brake sets budget=0, no further probes may run before next"
                            + " event");

            // When request slots are ALSO full (0 free slots + 0 KV), a no-op notification must
            // emit 0 probes.
            var regs = new ArrayList<DecodeEndpoint.RequestRegistration>();
            for (int i = 0; i < 20; i++) {
                regs.add(
                        d1.tryRegisterSelection("full-occ-" + i, d1.selectionSnapshot(), 0L, 0L, 50)
                                .value());
            }
            probes.set(0);
            notifier.notifyChanged(d1);
            Thread.sleep(100L);
            assertEquals(
                    0,
                    probes.get(),
                    "zero free request slots with 0 KV must emit 0 probes on heartbeat");
            for (var reg : regs) d1.releaseRequest(reg);
        } finally {
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void stage1BackpressureAllowsHighPriorityBypassAndRewindsOnDrain() throws Exception {
        var config = priorityQueueConfig(60_000L);
        ReflectionTestUtils.setField(config.getInternalRuntime(), "queuePlannerThreads", 2);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setDecisionBatchSize(1); // dispatchMaxConcurrency=2, prefillBufferCap=3
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(8L);

        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var p1 = prefillEndpoint(config, notifier, "10.0.23.1", 8001, "groupA");
        var p2 = prefillEndpoint(config, notifier, "10.0.23.2", 8002, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.23.3", 8003, "groupA");

        // Make p1 slow with 1 running task so 5,000-token p10 requests sit queued in
        // RouteDispatcher(p1) while p2 remains completely idle for the p90 bypass.
        var seed =
                p1.tryRegisterSelection("seed", p1.selectionSnapshot(), 10_000L, 10_000L).value();
        p1.confirmSelection(seed, ignored -> {}, 1L);
        var seedDone = new WorkerStatusResponse();
        seedDone.setAlive(true);
        var finished = new TaskInfo();
        finished.setRequestId("seed");
        finished.setInputLength(10_000L);
        finished.setPrefixLength(0L);
        finished.setExecutionTimeMs(10_000L);
        finished.setErrorCode(0L);
        seedDone.setFinishedTaskInfo(Map.of("seed", finished));
        EndpointTestSupport.applyStatus(p1, seedDone).run();

        var active =
                p1.tryRegisterSelection("active", p1.selectionSnapshot(), 10_000L, 10_000L).value();
        p1.confirmSelection(active, ignored -> {}, 1L);
        var running = new WorkerStatusResponse();
        running.setAlive(true);
        running.setRunningQueryLen(1);
        var activeTask = new TaskInfo();
        activeTask.setRequestId("active");
        activeTask.setInputLength(10_000L);
        activeTask.setPrefixLength(0L);
        activeTask.setPhase(TaskPhase.RUNNING);
        activeTask.setExecutionTimeMs(10L);
        running.setRunningTaskInfo(Map.of("active", activeTask));
        EndpointTestSupport.applyStatus(p1, running).run();
        var floorHold =
                p1.tryRegisterSelection("floor-hold", p1.selectionSnapshot(), 2_000L, 200L).value();

        var router = mock(RequestRouteSelector.class);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                new NoopPreemption(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(null);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                boolean high = ctx.getPriority() >= 90;
                                return SelectionResult.success(
                                        assignment(
                                                high ? p2 : p1,
                                                "groupA",
                                                high ? 1_000L : 5_000L,
                                                System.nanoTime()));
                            });
            when(router.selectAndRegister(
                            any(RequestContext.class),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                PrefillSelectionStrategy.Assignment asgn = inv.getArgument(2);
                                return SelectionResult.success(
                                        commitableRoute(ctx, asgn.endpoint(), d1, "groupA"));
                            });

            var lowFutures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 0; i < 5; i++) {
                lowFutures.add(
                        SchedulerTestServices.entry(lifecycle)
                                .submit(request(config, "r-bp-low-" + i, 10, "groupA", 5_000L, 0)));
            }
            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(scheduler, "dispatcher");
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return dispatcher.queuedCount("groupA") == 3
                                    && orderedQueue.size() == 2;
                        } finally {
                            lock.unlock();
                        }
                    });

            // High-priority p90 must bypass prefillBufferCap(3) filled with p10 entries.
            var highFuture =
                    SchedulerTestServices.entry(lifecycle)
                            .submit(request(config, "r-bp-high", 90, "groupA", 1_000L, 0));
            assertTrue(
                    highFuture.get(2, TimeUnit.SECONDS).isSuccess(),
                    "high-priority p90 must bypass Stage-1 backpressure caused by p10 entries");

            // Drain p1 (becomes idle -> SMOOTH allows p10 entries) and verify backpressured p10s
            // in orderedQueue immediately rewind and complete without waiting for 60s timer.
            p1.releaseRequest(floorHold);
            p1.releaseRequest(active);
            var idle = new WorkerStatusResponse();
            idle.setAlive(true);
            idle.setRunningQueryLen(0);
            EndpointTestSupport.applyStatus(p1, idle).run();

            for (var lf : lowFutures) {
                assertTrue(
                        lf.get(2, TimeUnit.SECONDS).isSuccess(),
                        "backpressured p10 requests in orderedQueue must immediately rewind and"
                                + " finish once RouteDispatcher drains below prefillBufferCap");
            }
        } finally {
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(p2);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void multiGroupBackpressureDoesNotFreezePeerGroupOrRewindCursor() throws Exception {
        var config = priorityQueueConfig(60_000L);
        ReflectionTestUtils.setField(config.getInternalRuntime(), "queuePlannerThreads", 2);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setDecisionBatchSize(1); // dispatchMaxConcurrency=2, prefillBufferCap=3
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(20L);
        dispatch.getSmooth().setMaxWaitingRequests(8);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(16);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(16L);

        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var pA = prefillEndpoint(config, notifier, "10.0.24.1", 8001, "groupA");
        var dA = decodeEndpoint(config, notifier, "10.0.24.2", 8002, "groupA");
        var pB = prefillEndpoint(config, notifier, "10.0.24.3", 8003, "groupB");
        var dB = decodeEndpoint(config, notifier, "10.0.24.4", 8004, "groupB");

        var holdA = holdSmoothFloor(pA, "a");
        var holdB = holdSmoothFloor(pB, "b");
        var router = mock(RequestRouteSelector.class);
        var spyQueue = spy(new OrderedRequestQueue(true));
        var runtime =
                new SchedulerTestServices(
                        new RequestRepository(),
                        mock(EndpointRegistry.class),
                        mock(DeliveryMetricsReporter.class),
                        mock(RequestSchedulerReporter.class),
                        SchedulerTestSupport.dispatcher(),
                        configService,
                        mock(EngineGrpcClient.class));
        var lifecycle =
                runtime.newLifecycle(
                        config,
                        SchedulingTestConfig.capacity(config),
                        mock(TheoryCacheHitReporter.class));
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.createStartedScheduler(
                                lifecycle,
                                config,
                                router,
                                new NoopPreemption(),
                                notifier,
                                spyQueue);
        runtime.registerScheduler(scheduler);
        var groupAProbes = new AtomicInteger();
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any()))
                    .thenAnswer(
                            inv ->
                                    inv.<RequestContext>getArgument(0)
                                                    .getRequestId()
                                                    .startsWith("r-mg-a-")
                                            ? "groupA"
                                            : "groupB");
            when(router.blockedEndpoint(any())).thenReturn(null);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv -> {
                                groupAProbes.incrementAndGet();
                                return SelectionResult.success(
                                        assignment(pA, "groupA", 5_000L, System.nanoTime()));
                            });
            when(router.choosePrefill(any(), eq("groupB")))
                    .thenAnswer(
                            inv ->
                                    SelectionResult.success(
                                            assignment(pB, "groupB", 5_000L, System.nanoTime())));
            when(router.selectAndRegister(
                            any(RequestContext.class),
                            any(),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                String group = inv.getArgument(1);
                                PrefillSelectionStrategy.Assignment asgn = inv.getArgument(2);
                                return SelectionResult.success(
                                        commitableRoute(
                                                ctx,
                                                asgn.endpoint(),
                                                "groupA".equals(group) ? dA : dB,
                                                group));
                            });

            var groupAFutures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 0; i < 5; i++) {
                groupAFutures.add(
                        SchedulerTestServices.entry(lifecycle)
                                .submit(request(config, "r-mg-a-" + i, 50, "groupA", 5_000L, 0)));
            }
            var groupBFutures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 0; i < 2; i++) {
                groupBFutures.add(
                        SchedulerTestServices.entry(lifecycle)
                                .submit(request(config, "r-mg-b-" + i, 20, "groupB", 5_000L, 0)));
            }
            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(scheduler, "dispatcher");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return dispatcher.queuedCount("groupA") == 3
                                    && dispatcher.queuedCount("groupB") == 2
                                    && spyQueue.size() == 2
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            // Release only groupB's Prefill hold: groupB p20 entries MUST dispatch immediately
            // despite groupA's backpressured p50s in orderedQueue, with ZERO beginScan() rewinds!
            clearInvocations(spyQueue);
            groupAProbes.set(0);
            releaseSmoothFloor(pB, holdB);
            for (var bf : groupBFutures) {
                assertTrue(
                        bf.get(2, TimeUnit.SECONDS).isSuccess(),
                        "groupA Stage-1 backpressure (p50) must not freeze healthy groupB (p20)"
                                + " in RouteDispatcher");
            }
            Thread.sleep(80L);
            long beginScans =
                    mockingDetails(spyQueue).getInvocations().stream()
                            .filter(inv -> "beginScan".equals(inv.getMethod().getName()))
                            .count();
            assertEquals(
                    0L,
                    beginScans,
                    "groupB dispatches must not rewind orderedQueue cursor for backpressured"
                            + " groupA");
            assertEquals(
                    0,
                    groupAProbes.get(),
                    "groupA backpressured requests must not be rescanned while groupA stays full");

            // Now release groupA's hold and verify all 5 groupA requests immediately rewind and
            // finish without waiting for the 60s periodic timer.
            releaseSmoothFloor(pA, holdA);
            for (var af : groupAFutures) {
                assertTrue(af.get(2, TimeUnit.SECONDS).isSuccess());
            }
        } finally {
            EndpointTestSupport.closeAndWait(pA);
            EndpointTestSupport.closeAndWait(dA);
            EndpointTestSupport.closeAndWait(pB);
            EndpointTestSupport.closeAndWait(dB);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void largeBurstReleaseThroughQueuedSmoothDispatcherDrainsAllSlotsWithoutPeriodicTimer()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        ReflectionTestUtils.setField(config.getInternalRuntime(), "queuePlannerThreads", 8);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setDecisionBatchSize(
                8); // wakeCap=8, dispatchMaxConcurrency=8, prefillBufferCap=16
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2); // floor = 2,000 tokens
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(10L);
        dispatch.getSmooth().setMaxWaitingRequests(16);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(32);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(16L);

        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var p1 = prefillEndpoint(config, notifier, "10.0.25.1", 8001, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.25.2", 8002, "groupA");
        var hold = holdSmoothFloor(p1, "burst");
        var blockers = new ArrayList<DecodeEndpoint.RequestRegistration>();
        for (int i = 0; i < 16; i++) {
            blockers.add(
                    d1.tryRegisterSelection("burst16-occ-" + i, d1.selectionSnapshot(), 0L, 0L, 50)
                            .value());
        }
        var router = mock(RequestRouteSelector.class);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                new NoopPreemption(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var decodeOpen = new AtomicBoolean(false);
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv ->
                                    decodeOpen.get()
                                            ? SelectionResult.success(
                                                    assignment(
                                                            p1,
                                                            "groupA",
                                                            5_000L,
                                                            System.nanoTime()))
                                            : SelectionResult.blocked(
                                                    new CapacityKey(
                                                            RoleType.DECODE,
                                                            "groupA",
                                                            d1.ipPort())));
            when(router.selectAndRegister(
                            any(RequestContext.class),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(inv -> tryCommitableRoute(inv.getArgument(0), p1, d1, "groupA"));

            var futures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 0; i < 20; i++) {
                futures.add(
                        SchedulerTestServices.entry(lifecycle)
                                .submit(request(config, "r-b16-" + i, 50, "groupA", 5_000L, 0)));
            }
            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(scheduler, "dispatcher");
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.size() == 20
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            // Release all 16 Decode slots at once (> wakeCap=8) while p1 holds SMOOTH floor so
            // Stage-1 queues entries into RouteDispatcher(QUEUED).
            decodeOpen.set(true);
            for (var reg : blockers) d1.releaseRequest(reg);
            blockers.clear();
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return dispatcher.queuedCount("groupA") >= 8;
                        } finally {
                            lock.unlock();
                        }
                    });

            // Release SMOOTH floor -> ALL 16 slots must drain and complete without waiting 60s.
            releaseSmoothFloor(p1, hold);
            RequestProtocolTestSupport.awaitCondition(
                    () -> futures.stream().filter(CompletableFuture::isDone).count() == 16L);
            long succeeded =
                    futures.stream()
                            .filter(CompletableFuture::isDone)
                            .map(CompletableFuture::join)
                            .filter(Response::isSuccess)
                            .count();
            assertEquals(
                    16L,
                    succeeded,
                    "releasing 16 Decode slots (>wakeCap=8) through SMOOTH RouteDispatcher(QUEUED)"
                            + " must drain all 16 without stalling until periodic timer");
        } finally {
            for (var reg : blockers) d1.releaseRequest(reg);
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void cancelledSingleProbeImmediatelyRefundsBudgetToNextSamePriorityWaiter() throws Exception {
        var config = priorityQueueConfig(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var p1 = prefillEndpoint(config, notifier, "10.0.26.1", 8001, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.26.2", 8002, "groupA");
        var occ = d1.tryRegisterSelection("cancel-occ", d1.selectionSnapshot(), 0L, 0L, 50).value();

        var router = mock(RequestRouteSelector.class);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                new NoopPreemption(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var decodeOpen = new AtomicBoolean(false);
        var probeInStage1 = new CountDownLatch(1);
        var releaseProbe = new CountDownLatch(1);
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if (!decodeOpen.get()) {
                                    return SelectionResult.blocked(
                                            new CapacityKey(
                                                    RoleType.DECODE, "groupA", d1.ipPort()));
                                }
                                if ("r-cancel-1".equals(ctx.getRequestId())) {
                                    probeInStage1.countDown();
                                    releaseProbe.await(2, TimeUnit.SECONDS);
                                }
                                return SelectionResult.success(
                                        assignment(p1, "groupA", 100L, System.nanoTime()));
                            });
            when(router.selectAndRegister(
                            any(RequestContext.class),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                PrefillSelectionStrategy.Assignment asgn = inv.getArgument(2);
                                return SelectionResult.success(
                                        commitableRoute(ctx, asgn.endpoint(), d1, "groupA"));
                            });

            var f1 =
                    SchedulerTestServices.entry(lifecycle)
                            .submit(request(config, "r-cancel-1", 50, "groupA", 100L, 0));
            var f2 =
                    SchedulerTestServices.entry(lifecycle)
                            .submit(request(config, "r-cancel-2", 50, "groupA", 100L, 0));
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.size() == 2
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            // Open 1 slot (budget=1) -> r-cancel-1 wakes as sole probe; cancel it in Stage-1.
            decodeOpen.set(true);
            d1.releaseRequest(occ);
            occ = null;
            assertTrue(probeInStage1.await(2, TimeUnit.SECONDS));
            assertTrue(f1.cancel(true));
            releaseProbe.countDown();

            // Same-priority r-cancel-2 MUST immediately receive the refunded probe budget and win!
            assertTrue(
                    f2.get(2, TimeUnit.SECONDS).isSuccess(),
                    "cancelling the sole woken probe in Stage-1 must immediately refund budget to"
                            + " the next same-priority waiter");
        } finally {
            releaseProbe.countDown();
            if (occ != null) d1.releaseRequest(occ);
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void closingLastDecodeEndpointImmediatelyWakesParkedWaitersToFailFast() throws Exception {
        var config = priorityQueueConfig(60_000L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);

        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var d1 = decodeEndpoint(config, notifier, "10.0.27.2", 8002, "groupA");
        var occ = d1.tryRegisterSelection("close-occ", d1.selectionSnapshot(), 0L, 0L, 50).value();

        var router = mock(RequestRouteSelector.class);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                new NoopPreemption(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv ->
                                    d1.acceptsNewRequests()
                                            ? SelectionResult.blocked(
                                                    new CapacityKey(
                                                            RoleType.DECODE, "groupA", d1.ipPort()))
                                            : SelectionResult.rejected(
                                                    Response.error(
                                                            StrategyErrorType.NO_DECODE_WORKER)));

            var futures = new ArrayList<CompletableFuture<Response>>();
            for (int i = 0; i < 3; i++) {
                futures.add(
                        SchedulerTestServices.entry(lifecycle)
                                .submit(request(config, "r-close-" + i, 50, "groupA", 100L, 0)));
            }
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.size() == 3
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            // Close sole Decode endpoint -> all parked waiters must wake immediately and fail fast.
            EndpointTestSupport.closeAndWait(d1);
            for (var future : futures) {
                var resp = future.get(2, TimeUnit.SECONDS);
                assertFalse(resp.isSuccess());
                assertEquals(StrategyErrorType.NO_DECODE_WORKER.getErrorCode(), resp.getCode());
            }
        } finally {
            d1.releaseRequest(occ);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void prefillAdmissionBlockedHeartbeatMustNotWakeParkedPrefillWaiters() throws Exception {
        var config = priorityQueueConfig(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter()
                .getRoles()
                .getPrefill()
                .getAdmission()
                .setMaxPendingComputeTokens(1_000L);

        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var p1 = prefillEndpoint(config, notifier, "10.0.28.1", 8001, "groupA");
        var runningReg =
                p1.tryRegisterSelection("running-prefill", p1.selectionSnapshot(), 100L, 100L)
                        .value();
        p1.confirmSelection(runningReg, ignored -> {}, 1L);
        var runningStatus = new WorkerStatusResponse();
        runningStatus.setAlive(true);
        runningStatus.setRunningQueryLen(1);
        runningStatus.setRunningTaskInfo(
                Map.of("running-prefill", task("running-prefill", TaskPhase.RUNNING, 100L)));
        EndpointTestSupport.applyStatus(p1, runningStatus).run();
        var heavy =
                p1.tryRegisterSelection("heavy-prefill", p1.selectionSnapshot(), 1_500L, 1_500L)
                        .value();
        assertTrue(
                p1.selectionSnapshot().admissionBlocked(),
                "test precondition: pendingComputeTokens >= maxPendingComputeTokens with running"
                        + " task must mark admissionBlocked=true while inflight slots remain free");

        var router = mock(RequestRouteSelector.class);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                new NoopPreemption(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var probes = new AtomicInteger();
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(p1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv -> {
                                probes.incrementAndGet();
                                return SelectionResult.blocked(
                                        new CapacityKey(RoleType.PREFILL, "groupA", p1.ipPort()));
                            });

            for (int i = 0; i < 5; i++) {
                SchedulerTestServices.entry(lifecycle)
                        .submit(request(config, "r-pblk-" + i, 50, "groupA", 500L, 0));
            }
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.size() == 5
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            // Heartbeat while admissionBlocked() stays true must emit 0 wakeups despite 6 free
            // inflight slots.
            probes.set(0);
            EndpointTestSupport.applyStatus(p1, runningStatus).run();
            notifier.notifyChanged(p1);
            Thread.sleep(100L);
            assertEquals(
                    0,
                    probes.get(),
                    "Prefill heartbeat while maxPendingComputeTokens admissionBlocked=true must"
                            + " not wake parked PREFILL waiters");
        } finally {
            p1.releaseRequest(heavy);
            p1.releaseRequest(runningReg);
            EndpointTestSupport.closeAndWait(p1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void scopeGateClosedGroupFastParksLowPriorityAndAllowsHighPriorityBypass() throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new NoopPreemption();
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
        var lowProbed = new AtomicInteger();
        var highProbed = new CountDownLatch(1);
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(null);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if ("low-new".equals(ctx.getRequestId())) {
                                    lowProbed.incrementAndGet();
                                } else if ("high-bypass".equals(ctx.getRequestId())) {
                                    highProbed.countDown();
                                }
                                return SelectionResult.blocked(
                                        new CapacityKey(RoleType.DECODE, "groupA", null));
                            });

            var seed = request(config, "seed-p50", 50, "groupA", 100L, 0);
            SchedulerTestServices.entry(lifecycle).submit(seed);
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(seed);
                        } finally {
                            lock.unlock();
                        }
                    });

            var low = request(config, "low-new", 30, "groupA", 100L, 0);
            SchedulerTestServices.entry(lifecycle).submit(low);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(low);
                        } finally {
                            lock.unlock();
                        }
                    });
            assertEquals(
                    0,
                    lowProbed.get(),
                    "lower-priority arrival on closed ScopeGate must fast-park without Stage-1");

            var high = request(config, "high-bypass", 90, "groupA", 100L, 0);
            SchedulerTestServices.entry(lifecycle).submit(high);
            assertTrue(
                    highProbed.await(2, TimeUnit.SECONDS),
                    "higher-priority arrival must bypass closed ScopeGate to attempt preemption");
        } finally {
            SchedulerTestSupport.shutdown(SchedulerTestSupport.runtime(lifecycle));
        }
    }

    @Test
    void decodePartialKvReleaseMustNotCausePriorityInversionBetweenParkedWaiters()
            throws Exception {
        var config = priorityQueueConfig(80L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(8L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new NoopPreemption();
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
        var p1 = prefillEndpoint(config, notifier, "10.0.5.1", 8001, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.5.2", 8002, "groupA");
        var availableKv = new AtomicLong(0L);
        var admissionOrder = new CopyOnWriteArrayList<String>();
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv ->
                                    SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime())));
            when(router.selectAndRegister(
                            any(RequestContext.class),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                long need = ctx.getRequest().getSeqLen();
                                while (true) {
                                    long cur = availableKv.get();
                                    if (cur < need) {
                                        return SelectionResult.blocked(
                                                new CapacityKey(
                                                        RoleType.DECODE, "groupA", d1.ipPort()));
                                    }
                                    if (availableKv.compareAndSet(cur, cur - need)) {
                                        admissionOrder.add(ctx.getRequestId());
                                        return SelectionResult.success(
                                                commitableRoute(ctx, p1, d1, "groupA"));
                                    }
                                }
                            });

            var highLarge = request(config, "high-p90-800kv", 90, "groupA", 800L, 0);
            var lowSmall = request(config, "low-p50-100kv", 50, "groupA", 100L, 0);
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var dispatcher =
                    (org.flexlb.balance.queue.RouteDispatcher)
                            ReflectionTestUtils.getField(scheduler, "dispatcher");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");

            var highFuture = SchedulerTestServices.entry(lifecycle).submit(highLarge);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(highLarge)
                                    && dispatcher.size() == 0
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            var lowFuture = SchedulerTestServices.entry(lifecycle).submit(lowSmall);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(lowSmall)
                                    && orderedQueue.isParked(highLarge)
                                    && dispatcher.size() == 0
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            // Partial KV release: 200 KV free (fits low-p50-100kv, not high-p90-800kv).
            availableKv.set(200L);
            notifier.notifyChanged(d1);
            Thread.sleep(200L);
            assertFalse(
                    lowFuture.isDone(),
                    "lower-priority small request must never overtake parked higher-priority"
                            + " large request on partial KV release");
            assertTrue(admissionOrder.isEmpty());

            // Full KV release: high-p90-800kv is admitted first, then low-p50-100kv.
            availableKv.set(1_000L);
            notifier.notifyChanged(d1);
            assertTrue(highFuture.get(2, TimeUnit.SECONDS).isSuccess());
            assertTrue(lowFuture.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(List.of("high-p90-800kv", "low-p50-100kv"), admissionOrder);
        } finally {
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void preemptionTimeoutDepartureWithNullAcquiredImmediatelyWakesLowerPriorityWaiter()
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
        var p1 = prefillEndpoint(config, notifier, "10.0.2.1", 8001, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.2.2", 8002, "groupA");
        try {
            var high = request(config, "preempt-timeout-p90", 90, "groupA", 100L, 0);
            high.setSchedulingMetadata(
                    SchedulingMetadata.of(90, "groupA", System.currentTimeMillis() + 250L, 50));
            var low = request(config, "waiter-p50", 50, "groupA", 100L, 0);
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv ->
                                    SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime())));
            when(router.selectAndRegister(
                            eq(high), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenReturn(
                            SelectionResult.blocked(
                                    new CapacityKey(RoleType.DECODE, "groupA", d1.ipPort())));
            when(router.selectAndRegister(
                            eq(low), eq("groupA"), any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            inv -> SelectionResult.success(commitableRoute(low, p1, d1, "groupA")));

            var highInPreemption = new CountDownLatch(1);
            preemption.onStart =
                    (selection, handler) -> {
                        preemption.installWork(selection, () -> handler.accept(null));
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

            long remainingMs =
                    high.getSchedulingMetadata().expiresAtMs() - System.currentTimeMillis() + 30L;
            if (remainingMs > 0L) {
                Thread.sleep(remainingMs);
            }
            preemption.triggerReady();
            assertFalse(
                    highFuture.get(2, TimeUnit.SECONDS).isSuccess(),
                    "timed-out preempting request must finish with timeout error");
            assertTrue(
                    lowFuture.get(2, TimeUnit.SECONDS).isSuccess(),
                    "expired preemption departure with acquired==null must wake lower-priority"
                            + " waiter immediately without waiting 60s");
        } finally {
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    // ==================== Track 2: Multi-role ENCODER + PREFILL ====================

    @Test
    void encoderAndPrefillMixedRouteConfirmsAndTracksBothRolesIndependently() throws Exception {
        var config = new FlexlbConfig();
        var notifier = new CapacityNotifier();
        var encoderStatus =
                createDiscovered(RoleType.ENCODER, "groupA", "10.0.3.1", 8001, 8002, null);
        var prefillStatus =
                createDiscovered(RoleType.PREFILL, "groupA", "10.0.3.2", 8003, 8004, null);
        var encoder = new EncoderEndpoint(encoderStatus, notifier);
        var prefill = prefillEndpoint(config, notifier, "10.0.3.2", 8003, "groupA");
        var encoderReport = new WorkerStatusResponse();
        encoderReport.setAlive(true);
        EndpointTestSupport.applyStatus(encoder, encoderReport).run();

        var repository = new RequestRepository();
        var timer =
                new ExpirationTimer(
                        repository,
                        (task, delayMs) -> new java.util.concurrent.CompletableFuture<>());
        var requestWork = Executors.newSingleThreadExecutor();
        var tracker =
                new RouteExecutionTracker(
                        repository, timer, mock(EngineRequestCanceller.class), requestWork);
        var responseDispatcher = new ResponseDispatcher(1);
        var lifecycle =
                new RequestLifecycle(
                        repository,
                        timer,
                        responseDispatcher,
                        tracker,
                        mock(TheoryCacheHitReporter.class));
        try {
            var ctx = request(config, "mixed-ep-1", 50, "groupA", 200L, 0);
            var responseFuture =
                    lifecycle.register(
                            ctx,
                            org.flexlb.worker.endpoint.StrategyErrorType.QUEUE_TIMEOUT,
                            () -> {});
            var attempt = lifecycle.tryBeginSelection(ctx);
            assertNotNull(attempt);

            var encReg =
                    encoder.tryRegisterSelection(
                                    "mixed-ep-1",
                                    encoder.selectionSnapshot(),
                                    true,
                                    "groupA",
                                    4,
                                    200L)
                            .value();
            var preReg =
                    prefill.tryRegisterSelection(
                                    "mixed-ep-1", prefill.selectionSnapshot(), 200L, -1L)
                            .value();
            var encStatus = new ServerStatus();
            encStatus.setRequestId("mixed-ep-1");
            encStatus.setRole(RoleType.ENCODER);
            encStatus.setGroup("groupA");
            encStatus.setSuccess(true);
            var preStatus = new ServerStatus();
            preStatus.setRequestId("mixed-ep-1");
            preStatus.setRole(RoleType.PREFILL);
            preStatus.setGroup("groupA");
            preStatus.setSuccess(true);
            var route =
                    new RequestRoute(
                            "mixed-ep-1",
                            config.getRequestLifecycle(),
                            List.of(
                                    SelectionTestSupport.encoder(encoder, encStatus, encReg),
                                    SelectionTestSupport.prefill(
                                            prefill, preStatus, 200L, preReg)));

            var commit = lifecycle.commitRoute(attempt, route);
            assertEquals(RequestLifecycle.RouteCommitResult.Status.COMMITTED, commit.status());
            assertTrue(responseFuture.get(2, TimeUnit.SECONDS).isSuccess());

            // Both Encoder AND Prefill must be committed (re-confirming either returns INVALID).
            assertEquals(
                    WorkerEndpoint.CommitStatus.INVALID_REGISTRATION,
                    encoder.confirmSelection(encReg, ignored -> {}));
            assertEquals(
                    WorkerEndpoint.CommitStatus.INVALID_REGISTRATION,
                    prefill.confirmSelection(preReg, ignored -> {}, 1L));

            // Encoder completion alone must NOT end the execution (Prefill is the final role).
            tracker.onWorkerRequestEvent(
                    ctx,
                    route,
                    new WorkerRequestEvent(
                            encReg,
                            RoleType.ENCODER,
                            encoder,
                            RequestEventType.COMPLETED,
                            0L,
                            "",
                            System.currentTimeMillis()));
            assertTrue(
                    repository.findActive("mixed-ep-1") != null,
                    "Encoder completion must not archive an ENCODER + PREFILL execution before"
                            + " Prefill completes");

            // Prefill completion finishes the execution and archives it cleanly.
            tracker.onWorkerRequestEvent(
                    ctx,
                    route,
                    new WorkerRequestEvent(
                            preReg,
                            RoleType.PREFILL,
                            prefill,
                            RequestEventType.COMPLETED,
                            0L,
                            "",
                            System.currentTimeMillis()));
            RequestProtocolTestSupport.awaitCondition(
                    () -> repository.findActive("mixed-ep-1") == null);
        } finally {
            timer.close();
            responseDispatcher.close();
            requestWork.shutdownNow();
            EndpointTestSupport.closeAndWait(encoder);
            EndpointTestSupport.closeAndWait(prefill);
        }
    }

    // ==================== Track 3: Boundary self-closure ====================

    @Test
    void commitRoutePostDispatchTrackerFailureDoesNotDoubleCompleteOrRollbackRoute()
            throws Exception {
        var config = new FlexlbConfig();
        var notifier = new CapacityNotifier();
        var p1 = prefillEndpoint(config, notifier, "10.0.4.1", 8001, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.4.2", 8002, "groupA");
        var repository = new RequestRepository();
        var timer =
                new ExpirationTimer(
                        repository,
                        (task, delayMs) -> new java.util.concurrent.CompletableFuture<>());
        var tracker = mock(RouteExecutionTracker.class);
        doThrow(new RuntimeException("tracker boom")).when(tracker).onRouteCommitted(any());
        var dispatcher = new ResponseDispatcher(1);
        var lifecycle =
                new RequestLifecycle(
                        repository, timer, dispatcher, tracker, mock(TheoryCacheHitReporter.class));
        try {
            var ctx = request(config, "post-dispatch-err", 50, "groupA", 100L, 0);
            var future =
                    lifecycle.register(
                            ctx,
                            org.flexlb.worker.endpoint.StrategyErrorType.QUEUE_TIMEOUT,
                            () -> {});
            var attempt = lifecycle.tryBeginSelection(ctx);
            assertNotNull(attempt);
            var route = commitableRoute(ctx, p1, d1, "groupA");

            var commit = lifecycle.commitRoute(attempt, route);
            assertEquals(RequestLifecycle.RouteCommitResult.Status.COMMITTED, commit.status());
            var response = future.get(2, TimeUnit.SECONDS);
            assertTrue(
                    response.isSuccess(),
                    "already dispatched success response must not be overwritten on post-dispatch"
                            + " tracker error");
            assertEquals(
                    1L,
                    d1.selectionSnapshot().usage().occupiedRequests(),
                    "already dispatched route must not be rolled back after response dispatch");
            assertNotNull(
                    ReflectionTestUtils.getField(lifecycle, "processingFailure"),
                    "post-dispatch tracker error must be recorded as processing failure");
        } finally {
            timer.close();
            dispatcher.close();
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(d1);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void scopeGateAndRouteDispatcherMustNotDeadlockWhenLowerPriorityHoldsProbeToken(boolean smooth)
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        if (smooth) {
            var dispatch = config.queueScheduler().getPrefillDispatch();
            dispatch.setPolicy(org.flexlb.config.scheduler.PrefillDispatchConfig.PolicyType.SMOOTH);
            dispatch.getSmooth().setBatchTokens(200L);
            dispatch.getSmooth().setSafetyFloorRatio(0.0);
        }
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new NoopPreemption();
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
        var p1 = prefillEndpoint(config, notifier, "10.0.6.1", 8001, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.6.2", 8002, "groupA");
        PrefillEndpoint.RequestRegistration smoothLoad = null;
        PrefillEndpoint.RequestRegistration smoothFloor = null;
        try {
            if (smooth) {
                // Seed EWMA=1000ms, active running batch, and safety-floor pending request so
                // low (100 tokens <= batchTokens 200) enters RouteDispatcher in TIMED state.
                var seedReg =
                        p1.tryRegisterSelection("smooth-seed", p1.selectionSnapshot(), 100L, -1L)
                                .value();
                p1.confirmSelection(seedReg, ignored -> {}, 1L);
                var finishedSeed = task("smooth-seed", TaskPhase.RUNNING, 100L);
                finishedSeed.setExecutionTimeMs(1_000L);
                var seedDone = new WorkerStatusResponse();
                seedDone.setAlive(true);
                seedDone.setRunningQueryLen(0);
                seedDone.setFinishedTaskInfo(Map.of("smooth-seed", finishedSeed));
                EndpointTestSupport.applyStatus(p1, seedDone).run();

                smoothLoad =
                        p1.tryRegisterSelection("smooth-holder", p1.selectionSnapshot(), 200L, -1L)
                                .value();
                p1.confirmSelection(smoothLoad, ignored -> {}, 1L);
                var runningTask = task("smooth-holder", TaskPhase.RUNNING, 200L);
                runningTask.setExecutionTimeMs(0L);
                var runningReport = new WorkerStatusResponse();
                runningReport.setAlive(true);
                runningReport.setRunningQueryLen(1);
                runningReport.setRunningTaskInfo(Map.of("smooth-holder", runningTask));
                EndpointTestSupport.applyStatus(p1, runningReport).run();
                smoothFloor =
                        p1.tryRegisterSelection("smooth-floor", p1.selectionSnapshot(), 40L, -1L)
                                .value();
            }
            var blockLowInStage1 = new AtomicBoolean(true);
            var decodeAvailable = new AtomicBoolean(false);
            var lowEnteredProbeStage1 = new CountDownLatch(1);
            var releaseLowStage1 = new CountDownLatch(1);
            var highEnteredStage1 = new CountDownLatch(1);
            var releaseHighStage1 = new CountDownLatch(1);

            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if ("low-probe-p50".equals(ctx.getRequestId())) {
                                    if (blockLowInStage1.get()) {
                                        return SelectionResult.blocked(
                                                new CapacityKey(
                                                        RoleType.DECODE, "groupA", d1.ipPort()));
                                    }
                                    lowEnteredProbeStage1.countDown();
                                    releaseLowStage1.await(2, TimeUnit.SECONDS);
                                    return SelectionResult.success(
                                            assignment(p1, "groupA", 100L, System.nanoTime()));
                                }
                                if (!decodeAvailable.get()) {
                                    if (!smooth) {
                                        highEnteredStage1.countDown();
                                        releaseHighStage1.await(2, TimeUnit.SECONDS);
                                    }
                                    return SelectionResult.blocked(
                                            new CapacityKey(
                                                    RoleType.DECODE, "groupA", d1.ipPort()));
                                }
                                return SelectionResult.success(
                                        assignment(p1, "groupA", 100L, System.nanoTime()));
                            });
            when(router.selectAndRegister(
                            any(RequestContext.class),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                if (!decodeAvailable.get()) {
                                    return SelectionResult.blocked(
                                            new CapacityKey(
                                                    RoleType.DECODE, "groupA", d1.ipPort()));
                                }
                                return SelectionResult.success(
                                        commitableRoute(ctx, p1, d1, "groupA"));
                            });

            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var dispatcher =
                    (org.flexlb.balance.queue.RouteDispatcher)
                            ReflectionTestUtils.getField(scheduler, "dispatcher");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");

            // 1. Park low-p50 in ScopeGate(DECODE, "groupA").
            var low = request(config, "low-probe-p50", 50, "groupA", 100L, 0);
            var lowFuture = SchedulerTestServices.entry(lifecycle).submit(low);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(low)
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            // 2. Pump low-p50 out of ScopeGate with probeScope=(DECODE, "groupA").
            blockLowInStage1.set(false);
            notifier.notifyChanged(d1);
            assertTrue(lowEnteredProbeStage1.await(2, TimeUnit.SECONDS));

            // 3. Interleave high-p90 so low-p50 ends up queued in RouteDispatcher while high-p90
            //    parks in ScopeGate(DECODE, "groupA").
            var high = request(config, "high-waiter-p90", 90, "groupA", 100L, 0);
            java.util.concurrent.CompletableFuture<org.flexlb.balance.request.Response> highFuture;
            if (!smooth) {
                highFuture = SchedulerTestServices.entry(lifecycle).submit(high);
                assertTrue(highEnteredStage1.await(2, TimeUnit.SECONDS));
                releaseLowStage1.countDown();
                RequestProtocolTestSupport.awaitCondition(
                        () -> {
                            lock.lock();
                            try {
                                return dispatcher.size() == 1;
                            } finally {
                                lock.unlock();
                            }
                        });
                releaseHighStage1.countDown();
            } else {
                releaseLowStage1.countDown();
                RequestProtocolTestSupport.awaitCondition(
                        () -> {
                            lock.lock();
                            try {
                                return dispatcher.size() == 1
                                        && ((Map<?, ?>)
                                                        ReflectionTestUtils.getField(
                                                                scheduler, "executing"))
                                                .isEmpty();
                            } finally {
                                lock.unlock();
                            }
                        });
                highFuture = SchedulerTestServices.entry(lifecycle).submit(high);
            }
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(high)
                                    && dispatcher.size() == 1
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            // 4. Release Decode (and SMOOTH holder); both high-p90 and low-p50 must complete
            //    without AB-BA deadlock.
            decodeAvailable.set(true);
            if (smoothFloor != null) {
                p1.releaseRequest(smoothFloor);
                smoothFloor = null;
            }
            if (smoothLoad != null) {
                p1.releaseRequest(smoothLoad);
                smoothLoad = null;
                var idleReport = new WorkerStatusResponse();
                idleReport.setAlive(true);
                idleReport.setRunningQueryLen(0);
                EndpointTestSupport.applyStatus(p1, idleReport).run();
            }
            notifier.notifyChanged(d1);

            assertTrue(
                    highFuture.get(2, TimeUnit.SECONDS).isSuccess(),
                    "high-priority waiter must not AB-BA deadlock behind lower-priority probe"
                            + " holder (smooth="
                            + smooth
                            + ")");
            assertTrue(
                    lowFuture.get(2, TimeUnit.SECONDS).isSuccess(),
                    "lower-priority queued entry must complete once high-priority barrier clears");
        } finally {
            if (smoothFloor != null) p1.releaseRequest(smoothFloor);
            if (smoothLoad != null) p1.releaseRequest(smoothLoad);
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void routeDispatcherPeriodicProbeRotatesPastOversizedHeadToAdmitSamePrioritySmallRequest()
            throws Exception {
        var config = priorityQueueConfig(30L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new NoopPreemption();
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
        var p1 = prefillEndpoint(config, notifier, "10.0.7.1", 8001, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.7.2", 8002, "groupA");
        var availableKv = new AtomicLong(0L);
        var stage1Barrier = new CountDownLatch(2);
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv -> {
                                stage1Barrier.countDown();
                                stage1Barrier.await(2, TimeUnit.SECONDS);
                                return SelectionResult.success(
                                        assignment(p1, "groupA", 100L, System.nanoTime()));
                            });
            when(router.selectAndRegister(
                            any(RequestContext.class),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                long need = ctx.getRequest().getSeqLen();
                                if (availableKv.get() < need) {
                                    return SelectionResult.blocked(
                                            new CapacityKey(
                                                    RoleType.DECODE, "groupA", d1.ipPort()));
                                }
                                return SelectionResult.success(
                                        commitableRoute(ctx, p1, d1, "groupA"));
                            });

            var big = request(config, "rd-big-800", 50, "groupA", 800L, 0);
            var small = request(config, "rd-small-100", 50, "groupA", 100L, 0);
            var bigFuture = SchedulerTestServices.entry(lifecycle).submit(big);
            var smallFuture = SchedulerTestServices.entry(lifecycle).submit(small);

            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var dispatcher =
                    (org.flexlb.balance.queue.RouteDispatcher)
                            ReflectionTestUtils.getField(scheduler, "dispatcher");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(big)
                                    && orderedQueue.isParked(small)
                                    && dispatcher.size() == 0
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            // 200 KV fits rd-small-100 but not rd-big-800; periodic probe must rotate past
            // rd-big-800 after its first re-block and admit rd-small-100.
            availableKv.set(200L);
            assertTrue(
                    smallFuture.get(2, TimeUnit.SECONDS).isSuccess(),
                    "periodic probe must preserve lastProbeRound across restore+park and admit"
                            + " same-priority small waiter");
            assertFalse(bigFuture.isDone(), "oversized head must remain blocked at 200 KV");

            availableKv.set(1_000L);
            notifier.notifyChanged(d1);
            assertTrue(bigFuture.get(2, TimeUnit.SECONDS).isSuccess());
        } finally {
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void stage2DecodeBlockedReleasesPlannedLoadPreservesSequenceAndRechoosesBestPrefillOnWake()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        var dispatch = config.queueScheduler().getPrefillDispatch();
        dispatch.setPolicy(PrefillDispatchConfig.PolicyType.SMOOTH);
        dispatch.getSmooth().setBatchTokens(10_000L);
        dispatch.getSmooth().setSafetyFloorRatio(0.2);
        dispatch.getSmooth().setLeadTimeRatio(0.2);
        dispatch.getSmooth().setMinLeadTimeMs(10L);
        dispatch.getSmooth().setMaxWaitingRequests(8);

        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var p1 = prefillEndpoint(config, notifier, "10.0.29.1", 8001, "groupA");
        var p2 = prefillEndpoint(config, notifier, "10.0.29.2", 8002, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.29.3", 8003, "groupA");
        var holdP1 = holdSmoothFloor(p1, "plana");

        var router = mock(RequestRouteSelector.class);
        var scheduler =
                (QueuedRequestScheduler)
                        SchedulerTestSupport.create(
                                configService,
                                mock(DeliveryMetricsReporter.class),
                                mock(RequestSchedulerReporter.class),
                                mock(TheoryCacheHitReporter.class),
                                router,
                                new NoopPreemption(),
                                notifier);
        var lifecycle = SchedulerTestServices.lifecycle(scheduler);
        var preferP2 = new AtomicBoolean(false);
        var stage2Attempts = new AtomicInteger();
        var admittedOrder = new CopyOnWriteArrayList<String>();
        DecodeEndpoint.RequestRegistration decodeOcc = null;
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any())).thenReturn("groupA");
            when(router.blockedEndpoint(any())).thenReturn(d1);
            when(router.choosePrefill(any(), eq("groupA")))
                    .thenAnswer(
                            inv -> {
                                var chosen = preferP2.get() ? p2 : p1;
                                return SelectionResult.success(
                                        assignment(chosen, "groupA", 5_000L, System.nanoTime()));
                            });
            when(router.selectAndRegister(
                            any(RequestContext.class),
                            eq("groupA"),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                PrefillSelectionStrategy.Assignment asgn = inv.getArgument(2);
                                stage2Attempts.incrementAndGet();
                                var result = tryCommitableRoute(ctx, asgn.endpoint(), d1, "groupA");
                                if (result.status() == SelectionResult.Status.SUCCESS) {
                                    admittedOrder.add(ctx.getRequestId());
                                }
                                return result;
                            });

            var first = request(config, "r-plana-first", 50, "groupA", 5_000L, 0);
            var firstFuture = SchedulerTestServices.entry(lifecycle).submit(first);
            var dispatcher =
                    (RouteDispatcher) ReflectionTestUtils.getField(scheduler, "dispatcher");
            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return dispatcher.size() == 1
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });
            long originalSeq = first.getPlacementSequence();
            assertEquals(
                    5_000L,
                    p1.plannedComputeTokens(),
                    "queued RouteDispatcher entry must carry Prefill PlannedLoad");

            // Saturate Decode, release SMOOTH floor on P1 -> first hits Stage-2 DECODE block,
            // MUST release P1 PlannedLoad, preserve originalSeq, park in OrderedRequestQueue,
            // and never spin.
            decodeOcc =
                    d1.tryRegisterSelection("plana-occ", d1.selectionSnapshot(), 0L, 0L, 50)
                            .value();
            releaseSmoothFloor(p1, holdP1);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(first)
                                    && dispatcher.size() == 0
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });
            assertEquals(
                    0L,
                    p1.plannedComputeTokens(),
                    "Stage-2 Decode block must immediately release Prefill PlannedLoad");
            assertEquals(
                    originalSeq,
                    first.getPlacementSequence(),
                    "returning to OrderedRequestQueue must preserve original placementSequence");
            int attemptsBeforeSleep = stage2Attempts.get();
            Thread.sleep(100L);
            assertEquals(
                    attemptsBeforeSleep,
                    stage2Attempts.get(),
                    "parked Decode waiter in OrderedRequestQueue must not spin");

            // Submit a newer same-priority request (higher sequence) and switch optimal Prefill to
            // P2; when Decode opens 1 slot, first MUST win FIFO order and re-choose P2!
            var second = request(config, "r-plana-second", 50, "groupA", 5_000L, 0);
            var secondFuture = SchedulerTestServices.entry(lifecycle).submit(second);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(second)
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            preferP2.set(true);
            d1.releaseRequest(decodeOcc);
            decodeOcc = null;
            assertTrue(firstFuture.get(2, TimeUnit.SECONDS).isSuccess());
            assertSame(
                    p2,
                    first.committedRoute().prefillEndpoint(),
                    "woken waiter must re-run Stage-1 choosePrefill and select newly optimal P2");
            assertEquals(originalSeq, first.getPlacementSequence());
            assertEquals(List.of("r-plana-first"), admittedOrder);
            assertFalse(secondFuture.isDone());
        } finally {
            if (decodeOcc != null) d1.releaseRequest(decodeOcc);
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(p2);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void crossScopeBarrierReleaseImmediatelyWakesLowerPriorityOnSuccessAndExecutingCancel()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var router = mock(RequestRouteSelector.class);
        var preemption = new NoopPreemption();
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
        var pA = prefillEndpoint(config, notifier, "10.0.8.1", 8001, "groupA");
        var dA = decodeEndpoint(config, notifier, "10.0.8.2", 8002, "groupA");
        var pB = prefillEndpoint(config, notifier, "10.0.8.3", 8003, "groupB");
        var dB = decodeEndpoint(config, notifier, "10.0.8.4", 8004, "groupB");
        var groupBReady = new AtomicBoolean(false);
        var pauseHigh2 = new AtomicBoolean(false);
        var high2Entered = new CountDownLatch(1);
        var releaseHigh2 = new CountDownLatch(1);
        try {
            when(router.usesDispatcher(any())).thenReturn(true);
            when(router.requiresDecode(any())).thenReturn(true);
            when(router.resolvePolicyGroup(any()))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                return ctx.getRequestId().startsWith("low-") ? "groupA" : null;
                            });
            when(router.blockedEndpoint(any())).thenReturn(null);
            when(router.choosePrefill(any(), any()))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                String id = ctx.getRequestId();
                                if (id.startsWith("low-")) {
                                    return SelectionResult.success(
                                            assignment(pA, "groupA", 100L, System.nanoTime()));
                                }
                                if ("high-cancel-p90".equals(id) && pauseHigh2.get()) {
                                    high2Entered.countDown();
                                    releaseHigh2.await(2, TimeUnit.SECONDS);
                                    return SelectionResult.closed();
                                }
                                if (!groupBReady.get()) {
                                    return SelectionResult.blocked(
                                            new CapacityKey(RoleType.DECODE, null, null));
                                }
                                return SelectionResult.success(
                                        assignment(pB, "groupB", 100L, System.nanoTime()));
                            });
            when(router.selectAndRegister(
                            any(RequestContext.class),
                            any(),
                            any(PrefillSelectionStrategy.Assignment.class)))
                    .thenAnswer(
                            inv -> {
                                RequestContext ctx = inv.getArgument(0);
                                PrefillSelectionStrategy.Assignment a = inv.getArgument(2);
                                var d = "groupA".equals(a.group()) ? dA : dB;
                                return SelectionResult.success(
                                        commitableRoute(ctx, a.endpoint(), d, a.group()));
                            });

            var orderedQueue =
                    (OrderedRequestQueue) ReflectionTestUtils.getField(scheduler, "orderedQueue");
            var lock = (ReentrantLock) ReflectionTestUtils.getField(scheduler, "lock");

            // Scenario A: unpinned high-p90 parks in (DECODE, null); low-p50 (groupA) parks in
            // CLOSED (DECODE, "groupA") by barrier while dA is free; dB frees -> high-p90 succeeds
            // on groupB -> low-p50 must wake immediately without waiting 60s.
            var high1 = request(config, "high-success-p90", 90, null, 100L, 0);
            var high1Future = SchedulerTestServices.entry(lifecycle).submit(high1);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(high1)
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });
            var low1 = request(config, "low-a-1", 50, "groupA", 100L, 0);
            var low1Future = SchedulerTestServices.entry(lifecycle).submit(low1);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(low1)
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            groupBReady.set(true);
            notifier.notifyChanged(dB);
            assertTrue(high1Future.get(2, TimeUnit.SECONDS).isSuccess());
            assertTrue(
                    low1Future.get(2, TimeUnit.SECONDS).isSuccess(),
                    "cross-scope SUCCESS on groupB must immediately lift barrier on groupA");

            // Scenario B: high-p90 is cancelled while executing -> low-p50 parked by barrier must
            // wake immediately without waiting 60s.
            groupBReady.set(false);
            var high2 = request(config, "high-cancel-p90", 90, null, 100L, 0);
            var high2Future = SchedulerTestServices.entry(lifecycle).submit(high2);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(high2)
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });
            var low2 = request(config, "low-a-2", 50, "groupA", 100L, 0);
            var low2Future = SchedulerTestServices.entry(lifecycle).submit(low2);
            RequestProtocolTestSupport.awaitCondition(
                    () -> {
                        lock.lock();
                        try {
                            return orderedQueue.isParked(low2)
                                    && ((Map<?, ?>)
                                                    ReflectionTestUtils.getField(
                                                            scheduler, "executing"))
                                            .isEmpty();
                        } finally {
                            lock.unlock();
                        }
                    });

            pauseHigh2.set(true);
            notifier.notifyChanged(dB);
            assertTrue(high2Entered.await(2, TimeUnit.SECONDS));
            lifecycle.cancel(high2, CancelReason.CLIENT_CANCELLED);
            releaseHigh2.countDown();
            assertFalse(high2Future.get(2, TimeUnit.SECONDS).isSuccess());
            assertTrue(
                    low2Future.get(2, TimeUnit.SECONDS).isSuccess(),
                    "cancelling executing high-priority request must immediately lift barrier");
        } finally {
            releaseHigh2.countDown();
            EndpointTestSupport.closeAndWait(pA);
            EndpointTestSupport.closeAndWait(dA);
            EndpointTestSupport.closeAndWait(pB);
            EndpointTestSupport.closeAndWait(dB);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    @Test
    void defaultRequestPreemptionStartCleanupOnPostPutExceptionAndFailedRegistration() {
        var config = priorityQueueConfig(60_000L);
        SchedulingTestConfig.allowVictim(config, PreemptionStage.DECODE_ENGINE_OWNED);
        var preemption =
                new DefaultRequestPreemption(
                        mock(RequestRepository.class),
                        mock(RequestSchedulerReporter.class),
                        SchedulingTestConfig.configService(config),
                        new DecodePreemptionPlanner());
        var wakeups = new AtomicInteger();
        preemption.setWakeup(wakeups::incrementAndGet);

        var capacity = new DecodeResources.AdmissionCapacity(1L, 100L, 0L);
        var status = createDiscovered(RoleType.DECODE, "groupA", "10.0.9.1", 8000, 8001, null);
        var runningLow =
                new DecodeResources.DecodeRequestView(
                        "run-p10",
                        10,
                        100L,
                        100L,
                        org.flexlb.worker.status.DecodeTaskPhase.RUNNING,
                        new DecodeEndpoint.RequestRegistration(
                                status.getGenerationId(), "run-p10"));
        var resourceSnap =
                new DecodeResources.ResourceSnapshot(
                        new DecodeEndpoint.SelectionSnapshot(
                                "10.0.9.1:8000",
                                status.getGenerationId(),
                                status.topologySnapshot(),
                                1L,
                                new DecodeResources.CapacityUsage(1L, 1L, 1_000L, 900L, 0L, 0L),
                                capacity),
                        Map.of("run-p10", runningLow));
        var helperDecode = EndpointTestSupport.decode(status, capacity);
        var ctx1 = request(config, "preempt-ex", 90, "groupA", 100L, 0);
        var attempt1 = RequestProtocolTestSupport.admissionHandle(ctx1);
        var wait1 =
                helperDecode.createResourceWait(
                        ctx1, attempt1.id(), 90, ctx1.getRequestExpiresAtMs(), 100L, 100L);
        var ctx2 = request(config, "preempt-false", 90, "groupA", 100L, 0);
        var attempt2 = RequestProtocolTestSupport.admissionHandle(ctx2);
        var wait2 =
                helperDecode.createResourceWait(
                        ctx2, attempt2.id(), 90, ctx2.getRequestExpiresAtMs(), 100L, 100L);

        try {
            // (1) Exception AFTER decodePreemptionWaits.put (inside registerResourceWait).
            var throwingDecode = mock(DecodeEndpoint.class);
            when(throwingDecode.acceptsNewRequests()).thenReturn(true);
            when(throwingDecode.admissionCapacity()).thenReturn(capacity);
            when(throwingDecode.resourceSnapshot()).thenReturn(resourceSnap);
            when(throwingDecode.createResourceWait(
                            eq(ctx1),
                            eq(attempt1.id()),
                            eq(90),
                            org.mockito.ArgumentMatchers.anyLong(),
                            eq(100L),
                            eq(100L)))
                    .thenReturn(wait1);
            when(throwingDecode.registerResourceWait(wait1))
                    .thenThrow(new RuntimeException("register boom"));

            assertThrows(
                    RuntimeException.class,
                    () -> preemption.start(attempt1, throwingDecode, ignored -> {}));
            assertTrue(preemption.pendingWork().isEmpty());
            assertTrue(preemption.isIdle());
            assertEquals(0, wakeups.get());
            verify(throwingDecode).removeResourceWait(wait1);

            // (2) registerResourceWait returns false AFTER put -> must return false & stay idle.
            var rejectingDecode = mock(DecodeEndpoint.class);
            when(rejectingDecode.acceptsNewRequests()).thenReturn(true);
            when(rejectingDecode.admissionCapacity()).thenReturn(capacity);
            when(rejectingDecode.resourceSnapshot()).thenReturn(resourceSnap);
            when(rejectingDecode.createResourceWait(
                            eq(ctx2),
                            eq(attempt2.id()),
                            eq(90),
                            org.mockito.ArgumentMatchers.anyLong(),
                            eq(100L),
                            eq(100L)))
                    .thenReturn(wait2);
            when(rejectingDecode.registerResourceWait(wait2)).thenReturn(false);

            assertFalse(
                    preemption.start(attempt2, rejectingDecode, ignored -> {}),
                    "failed registerResourceWait must return false instead of installing ghost"
                            + " work");
            assertTrue(preemption.pendingWork().isEmpty());
            assertTrue(preemption.isIdle());
            assertEquals(0, wakeups.get());
            verify(rejectingDecode).removeResourceWait(wait2);
        } finally {
            EndpointTestSupport.closeAndWait(helperDecode);
            preemption.close();
        }
    }

    @Test
    void closeDuringStage2SelectRouteAndPreemptionWaitCompletesPendingRequestsWithoutHanging()
            throws Exception {
        var config = priorityQueueConfig(60_000L);
        ReflectionTestUtils.setField(config.getInternalRuntime(), "queuePlannerThreads", 4);
        var configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        var notifier = new CapacityNotifier();
        var p1 = prefillEndpoint(config, notifier, "10.0.10.1", 8000, "groupA");
        var d1 = decodeEndpoint(config, notifier, "10.0.10.2", 8010, "groupA");

        var stage2Entered = new CountDownLatch(1);
        var releaseStage2 = new CountDownLatch(1);
        var preemptionInstalled = new CountDownLatch(1);
        var router = mock(RequestRouteSelector.class);
        when(router.usesDispatcher(any())).thenReturn(true);
        when(router.requiresDecode(any())).thenReturn(true);
        when(router.resolvePolicyGroup(any())).thenReturn("groupA");
        when(router.blockedEndpoint(any())).thenReturn(d1);
        when(router.choosePrefill(any(), any()))
                .thenAnswer(
                        inv ->
                                SelectionResult.success(
                                        assignment(p1, "groupA", 100L, System.nanoTime())));
        when(router.selectAndRegister(any(), any(), any(PrefillSelectionStrategy.Assignment.class)))
                .thenAnswer(
                        inv -> {
                            var req = inv.getArgument(0, RequestContext.class);
                            if ("stage2-inflight".equals(req.getRequestId())) {
                                stage2Entered.countDown();
                                assertTrue(releaseStage2.await(5, TimeUnit.SECONDS));
                                return tryCommitableRoute(req, p1, d1, "groupA");
                            }
                            return SelectionResult.blocked(
                                    new CapacityKey(RoleType.DECODE, "groupA", d1.ipPort()));
                        });

        var preemption = new ControllablePreemption();
        preemption.onStart =
                (selection, handler) -> {
                    preemption.installWork(selection, () -> handler.accept(null));
                    preemptionInstalled.countDown();
                };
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
        try {
            var stage2Req = request(config, "stage2-inflight", 90, "groupA", 100L, 0);
            var preemptReq = request(config, "stage2-preempt-wait", 90, "groupA", 100L, 0);
            var stage2Future = SchedulerTestServices.entry(lifecycle).submit(stage2Req);
            var preemptFuture = SchedulerTestServices.entry(lifecycle).submit(preemptReq);

            assertTrue(stage2Entered.await(3, TimeUnit.SECONDS));
            assertTrue(preemptionInstalled.await(3, TimeUnit.SECONDS));

            // Call scheduler.close() directly (without external cancelActiveRequestsOnShutdown)
            // while stage2Req is inside Stage-2 selectRoute and preemptReq is in preemption wait.
            var closer = Executors.newSingleThreadExecutor();
            try {
                var closeFuture = closer.submit(scheduler::close);
                RequestProtocolTestSupport.awaitCondition(
                        () ->
                                Boolean.TRUE.equals(
                                        ReflectionTestUtils.getField(scheduler, "stopped")));
                releaseStage2.countDown();
                closeFuture.get(5, TimeUnit.SECONDS);
            } finally {
                closer.shutdownNow();
            }

            var stage2Resp = stage2Future.get(3, TimeUnit.SECONDS);
            assertFalse(stage2Resp.isSuccess());
            assertEquals(StrategyErrorType.DISPATCH_FAILED.getErrorCode(), stage2Resp.getCode());

            var preemptResp = preemptFuture.get(3, TimeUnit.SECONDS);
            assertFalse(preemptResp.isSuccess());
            assertEquals(StrategyErrorType.DISPATCH_FAILED.getErrorCode(), preemptResp.getCode());

            assertEquals(0L, p1.selectionSnapshot().outstandingRequests());
            assertEquals(0L, d1.selectionSnapshot().usage().occupiedRequests());
        } finally {
            releaseStage2.countDown();
            EndpointTestSupport.closeAndWait(p1);
            EndpointTestSupport.closeAndWait(d1);
            var runtime = SchedulerTestSupport.runtime(lifecycle);
            SchedulerTestSupport.closeRequestWork(runtime);
            SchedulerTestSupport.shutdown(runtime);
        }
    }

    // ==================== Helpers ====================

    private static FlexlbConfig priorityQueueConfig(long capacityCheckIntervalMs) {
        var config = SchedulingTestConfig.newConfig();
        SchedulingTestConfig.usePriorityQueue(config);
        config.queueScheduler().setCapacityCheckIntervalMs(capacityCheckIntervalMs);
        config.getRouter().getRoles().getPrefill().getAdmission().setMaxInflightRequests(8);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(4L);
        return config;
    }

    private static RequestContext request(
            FlexlbConfig config,
            String id,
            int priority,
            String group,
            long seqLen,
            int maxNewTokens) {
        var ctx = new RequestContext(config);
        ctx.setRequest(
                Request.builder()
                        .requestId(id)
                        .seqLen(seqLen)
                        .blockSize(1L)
                        .maxNewTokens(maxNewTokens)
                        .build());
        ctx.setSchedulingMetadata(
                SchedulingMetadata.of(priority, group, System.currentTimeMillis() + 60_000L, 50));
        return ctx;
    }

    private static TaskInfo task(String id, TaskPhase phase, long inputLength) {
        var info = new TaskInfo();
        info.setRequestId(id);
        info.setPhase(phase);
        info.setInputLength(inputLength);
        return info;
    }

    private static PrefillEndpoint prefillEndpoint(
            FlexlbConfig config, CapacityNotifier notifier, String ip, int port, String group) {
        var status = createDiscovered(RoleType.PREFILL, group, ip, port, port + 1, null);
        var endpoint =
                EndpointTestSupport.prefill(
                        status,
                        config,
                        mock(EngineRequestCanceller.class),
                        new RequestRepository(),
                        mock(DeliveryMetricsReporter.class));
        ReflectionTestUtils.setField(endpoint, "capacityNotifier", notifier);
        var report = new WorkerStatusResponse();
        report.setAlive(true);
        EndpointTestSupport.applyStatus(endpoint, report).run();
        return endpoint;
    }

    private static DecodeEndpoint decodeEndpoint(
            FlexlbConfig config, CapacityNotifier notifier, String ip, int port, String group) {
        var status = createDiscovered(RoleType.DECODE, group, ip, port, port + 1, null);
        var endpoint = EndpointTestSupport.decode(status, config);
        ReflectionTestUtils.setField(endpoint, "capacityNotifier", notifier);
        var report = new WorkerStatusResponse();
        report.setAlive(true);
        report.setTotalKvCacheTokens(10_000L);
        report.setAvailableKvCacheTokens(10_000L);
        EndpointTestSupport.applyStatus(endpoint, report).run();
        return endpoint;
    }

    private static SmoothFloorHold holdSmoothFloor(PrefillEndpoint prefill, String tag) {
        var seed =
                prefill.tryRegisterSelection(
                                "seed-" + tag, prefill.selectionSnapshot(), 10_000L, 10_000L)
                        .value();
        prefill.confirmSelection(seed, ignored -> {}, 1L);
        var seedDone = new WorkerStatusResponse();
        seedDone.setAlive(true);
        var finished = new TaskInfo();
        finished.setRequestId("seed-" + tag);
        finished.setInputLength(10_000L);
        finished.setPrefixLength(0L);
        finished.setExecutionTimeMs(10_000L);
        finished.setErrorCode(0L);
        seedDone.setFinishedTaskInfo(Map.of("seed-" + tag, finished));
        EndpointTestSupport.applyStatus(prefill, seedDone).run();

        var active =
                prefill.tryRegisterSelection(
                                "active-" + tag, prefill.selectionSnapshot(), 10_000L, 10_000L)
                        .value();
        prefill.confirmSelection(active, ignored -> {}, 1L);
        var running = new WorkerStatusResponse();
        running.setAlive(true);
        running.setRunningQueryLen(1);
        var activeTask = new TaskInfo();
        activeTask.setRequestId("active-" + tag);
        activeTask.setInputLength(10_000L);
        activeTask.setPrefixLength(0L);
        activeTask.setPhase(TaskPhase.RUNNING);
        activeTask.setExecutionTimeMs(10L);
        running.setRunningTaskInfo(Map.of("active-" + tag, activeTask));
        EndpointTestSupport.applyStatus(prefill, running).run();
        var floorHold =
                prefill.tryRegisterSelection(
                                "floor-" + tag, prefill.selectionSnapshot(), 2_000L, 200L)
                        .value();
        return new SmoothFloorHold(active, floorHold);
    }

    private static void releaseSmoothFloor(PrefillEndpoint prefill, SmoothFloorHold hold) {
        prefill.releaseRequest(hold.floorHold());
        prefill.releaseRequest(hold.active());
        var idle = new WorkerStatusResponse();
        idle.setAlive(true);
        idle.setRunningQueryLen(0);
        EndpointTestSupport.applyStatus(prefill, idle).run();
    }

    private static PrefillSelectionStrategy.Assignment assignment(
            PrefillEndpoint endpoint, String group, long computeTokens, long chosenAtNanos) {
        var snap = endpoint.selectionSnapshot();
        var selection =
                new PrefillSelectionStrategy.Selection(
                        endpoint.ipPort(),
                        snap.generationId(),
                        computeTokens,
                        0L,
                        0L,
                        0L,
                        null,
                        endpoint,
                        null,
                        snap);
        return new PrefillSelectionStrategy.Assignment(
                RoleType.PREFILL, group, group, selection, chosenAtNanos);
    }

    private static RequestRoute commitableRoute(
            RequestContext ctx, PrefillEndpoint prefill, DecodeEndpoint decode, String group) {
        return tryCommitableRoute(ctx, prefill, decode, group).value();
    }

    private static SelectionResult<RequestRoute, CapacityKey> tryCommitableRoute(
            RequestContext ctx, PrefillEndpoint prefill, DecodeEndpoint decode, String group) {
        WorkerEndpoint.Registration<DecodeEndpoint.RequestRegistration> dReg;
        do {
            dReg =
                    decode.tryRegisterSelection(
                            ctx.getRequestId(),
                            decode.selectionSnapshot(),
                            0L,
                            0L,
                            ctx.getPriority());
        } while (dReg.status() == WorkerEndpoint.RegistrationStatus.VERSION_CONFLICT);
        if (dReg.status() != WorkerEndpoint.RegistrationStatus.REGISTERED) {
            return SelectionResult.blocked(
                    new CapacityKey(RoleType.DECODE, group, decode.ipPort()));
        }
        WorkerEndpoint.Registration<PrefillEndpoint.RequestRegistration> pReg;
        do {
            pReg =
                    prefill.tryRegisterSelection(
                            ctx.getRequestId(), prefill.selectionSnapshot(), 100L, -1L);
        } while (pReg.status() == WorkerEndpoint.RegistrationStatus.VERSION_CONFLICT);
        if (pReg.status() != WorkerEndpoint.RegistrationStatus.REGISTERED) {
            decode.rollbackSelection(dReg.value());
            return SelectionResult.blocked(
                    new CapacityKey(RoleType.PREFILL, group, prefill.ipPort()));
        }
        var pStatus = new ServerStatus();
        pStatus.setRequestId(ctx.getRequestId());
        pStatus.setRole(RoleType.PREFILL);
        pStatus.setGroup(group);
        pStatus.setSuccess(true);
        var dStatus = new ServerStatus();
        dStatus.setRequestId(ctx.getRequestId());
        dStatus.setRole(RoleType.DECODE);
        dStatus.setGroup(group);
        dStatus.setSuccess(true);
        return SelectionResult.success(
                new RequestRoute(
                        ctx.getRequestId(),
                        ctx.getConfig().getRequestLifecycle(),
                        List.of(
                                SelectionTestSupport.prefill(prefill, pStatus, 100L, pReg.value()),
                                SelectionTestSupport.decode(decode, dStatus, dReg.value()))));
    }

    private record SmoothFloorHold(
            PrefillEndpoint.RequestRegistration active,
            PrefillEndpoint.RequestRegistration floorHold) {}

    /**
     * No-op preemption collaborator for tests that verify ScopeGate queuing without preemption.
     */
    private static final class NoopPreemption implements RequestPreemption {
        @Override
        public void setWakeup(Runnable wakeup) {}

        @Override
        public boolean start(
                RequestContext.SelectionAttempt selection,
                WorkerEndpoint endpoint,
                Consumer<RoleSelection> handler) {
            return false;
        }

        @Override
        public void cancel(RequestContext request) {}

        @Override
        public void onCapacityChanged(WorkerEndpoint endpoint) {}

        @Override
        public long snapshotVersion() {
            return 0L;
        }

        @Override
        public List<Work> pendingWork() {
            return List.of();
        }

        @Override
        public boolean isIdle() {
            return true;
        }

        @Override
        public void stopAdmission() {}

        @Override
        public void close() {}
    }

    /**
     * Controllable preemption stub that gates ready delivery until triggered or cancelled.
     */
    private static final class ControllablePreemption implements RequestPreemption {
        private final List<Work> works = new CopyOnWriteArrayList<>();
        private final AtomicLong version = new AtomicLong();

        private volatile Runnable wakeup = () -> {};

        private volatile boolean ready;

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
            if (onStart == null) return false;
            onStart.accept(selection, resultHandler);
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
            boolean matched =
                    works.stream().anyMatch(w -> w.selection().requestContext() == request);
            if (matched) {
                ready = true;
                version.incrementAndGet();
                wakeup.run();
            }
        }

        @Override
        public void stopAdmission() {
            if (!works.isEmpty()) triggerReady();
        }

        @Override
        public boolean isIdle() {
            return works.isEmpty();
        }

        @Override
        public void close() {
            works.clear();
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
