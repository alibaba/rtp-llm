package org.flexlb.balance.strategy;

import lombok.extern.slf4j.Slf4j;
import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.WorkerEndpoint;
import org.flexlb.balance.scheduler.ScheduledRequest.DecodeBinding;
import org.flexlb.config.ConfigService;
import org.flexlb.config.PreemptionConfig;
import org.flexlb.config.QueueOrderingConfig;
import org.flexlb.config.SchedulerConfig;
import org.flexlb.config.VictimStage;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.enums.TaskPhase;
import org.flexlb.sync.status.WorkerDirectory;
import org.flexlb.testfixture.TaskInfo;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.Mockito;

import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Slf4j
class DecodeSelectorTest {

    private ConfigService configService;
    private Map<String, WorkerStatus> decodeStatuses;

    @BeforeEach
    void setUp() {
        configService = Mockito.mock(ConfigService.class);
        Mockito.when(configService.loadBalanceConfig()).thenReturn(StrategyTestSupport.config());
        decodeStatuses = new HashMap<>();
    }

    WorkerStatus createWorkerStatus(String ip) {
        return createWorkerStatus(ip, null);
    }

    WorkerStatus createWorkerStatus(String ip, String group) {
        return StrategyTestSupport.workerStatus(
                RoleType.DECODE, group, ip, 8080, 9090,
                true, 0L, 0L);
    }

    /** Create an EndpointRegistry with DecodeEndpoints registered for each WorkerStatus entry. */
    private EndpointRegistry createDecodeRegistry(Map<String, WorkerStatus> workerMap) {
        EndpointRegistry registry = StrategyTestSupport.endpointRegistry(configService);
        for (Map.Entry<String, WorkerStatus> entry : workerMap.entrySet()) {
            WorkerStatus ws = entry.getValue();
            StrategyTestSupport.publishEndpoint(registry,
                    RoleType.DECODE, entry.getKey(), ws);
        }
        return registry;
    }

    private WorkerStatus registerWorker(String ip, long totalKv, long availableKv) {
        WorkerStatus worker = createWorkerStatus(ip);
        setKv(worker, totalKv, availableKv);
        decodeStatuses.put(ip + ":8080", worker);
        return worker;
    }

    private EndpointRegistry decodeRegistry() {
        return createDecodeRegistry(decodeStatuses);
    }

    private DecodeSelector availableStrategy(EndpointRegistry registry) {
        return new DecodeSelector(new WorkerDirectory(registry));
    }

    private BalanceContext context(long sequenceLength, long requestId) {
        Request request = new Request();
        request.setSeqLen(sequenceLength);
        request.setRequestId(String.valueOf(requestId));
        BalanceContext context = new BalanceContext(configService.loadBalanceConfig());
        context.setRequest(request);
        return context;
    }

    @ParameterizedTest
    @ValueSource(longs = {1, 64})
    void lateDispatchReranksWhenTheSelectedWorkerVersionChanges(long limit) {
        configureCost("running_size");
        configService.loadBalanceConfig().getRouter().getRoles().getDecode()
                .getAvailability().setMaxEngineRequests(limit);
        registerWorker("127.0.0.1", 10_000, 10_000);
        registerWorker("127.0.0.2", 10_000, 10_000);
        EndpointRegistry registry = decodeRegistry();
        try {
            WorkerDirectory actual = new WorkerDirectory(registry);
            List<DecodeEndpoint.DecodeRoutingView> stale = actual.decodeRoutingSnapshot(null);
            var first = decodeEndpoint(registry, "127.0.0.1:8080");
            reservePinned(first, 123L, 100, 100, 50);
            WorkerDirectory racing = Mockito.mock(WorkerDirectory.class);
            Mockito.when(racing.decodeRoutingSnapshot(null)).thenReturn(stale).thenAnswer(call -> actual.decodeRoutingSnapshot(null));
            Mockito.when(racing.observeDecodeCapacity(null, 0)).thenReturn(actual.observeDecodeCapacity(null, 0));
            Mockito.when(racing.captureDecodeGeneration(Mockito.any()))
                    .thenAnswer(invocation -> actual.captureDecodeGeneration(invocation.getArgument(0)));
            DecodeBinding request = DecodeBinding.capture(context(100, 456L));
            var result = new DecodeSelector(racing).tryDispatch(request, null, false);
            Assertions.assertTrue(result.accepted());
            Mockito.verify(racing, Mockito.times(2)).decodeRoutingSnapshot(null);
            var granted = result.value();
            Assertions.assertEquals("127.0.0.2", granted.status().getServerIp());
            Assertions.assertNull(first.reservationHandle(request.requestId()));
            Assertions.assertEquals(1, granted.endpoint().routingView().engineCapacityUsed());
            Assertions.assertTrue(granted.permit().release());
            Assertions.assertTrue(granted.endpoint().release(granted.reservation(),
                    DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK).released());
            Assertions.assertEquals(0, granted.endpoint().routingView().engineCapacityUsed());
        } finally {
            registry.close();
        }
    }

    @Test
    void lateDispatchWaitsForCompatibleGroupAndRemembersAnEdgeBeforeSubscription() {
        configureCost("running_size");
        configService.loadBalanceConfig().getRouter().getRoles().getDecode()
                .getAvailability().setMaxEngineRequests(1L);
        WorkerStatus target = createWorkerStatus("127.0.0.1", "target");
        WorkerStatus other = createWorkerStatus("127.0.0.2", "other");
        setKv(target, 10_000, 10_000);
        setKv(other, 10_000, 10_000);
        EndpointRegistry registry = createDecodeRegistry(Map.of(target.getIpPort(), target, other.getIpPort(), other));
        try {
            DecodeSelector selector = availableStrategy(registry);
            var occupied = selector.tryDispatch(DecodeBinding.capture(context(100, 10L)), "target", false).value();
            var unrelated = selector.tryDispatch(DecodeBinding.capture(context(100, 20L)), "other", false).value();
            var blocked = selector.tryDispatch(DecodeBinding.capture(context(100, 30L)), "target", false);
            Assertions.assertTrue(blocked.boundary().unavailable());
            var edge = blocked.boundary().availability();
            Runnable listener = Mockito.mock(Runnable.class);
            edge.addListener(listener);
            unrelated.permit().release();
            unrelated.endpoint().release(unrelated.reservation(), DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK);
            Assertions.assertFalse(edge.isAvailable());
            Mockito.verifyNoInteractions(listener);
            var beforeRelease = selector.tryDispatch(DecodeBinding.capture(context(100, 31L)), "target", false)
                    .boundary().availability();
            occupied.permit().release();
            occupied.endpoint().release(occupied.reservation(), DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK);
            Mockito.verify(listener, Mockito.atLeastOnce()).run();
            edge.removeListener(listener);
            beforeRelease.addListener(listener);
            Assertions.assertTrue(beforeRelease.isAvailable(), "release between search and listener install must wake retry");
            beforeRelease.removeListener(listener);
        } finally {
            registry.close();
        }
    }

    @Test
    void lowPriorityPermitHandoffWakesPreemptionWhileFleetRemainsFull() {
        configureCost("running_size");
        configService.loadBalanceConfig().getRouter().getRoles().getDecode()
                .getAvailability().setMaxEngineRequests(1L);
        registerWorker("127.0.0.1", 10_000, 10_000);
        EndpointRegistry registry = decodeRegistry();
        try {
            var selector = availableStrategy(registry);
            var low = context(100, 31L);
            low.getRequest().setPriority(20);
            var granted = selector.tryDispatch(DecodeBinding.capture(low), null, false).value();

            var high = context(100, 32L);
            high.getRequest().setPriority(90);
            var ordinary = selector.tryDispatch(DecodeBinding.capture(high), null, false).boundary().availability();
            var preemptive = selector.tryDispatch(DecodeBinding.capture(high), null, true).boundary().availability();
            var equal = selector.tryDispatch(DecodeBinding.capture(low), null, true).boundary().availability();
            Runnable wake = Mockito.mock(Runnable.class);
            preemptive.addListener(wake);
            Assertions.assertFalse(preemptive.isAvailable());

            Assertions.assertEquals(DecodeEndpoint.EngineDispatchPermitTransferStatus.TRANSFERRED, granted.permit().dispatch());
            granted.endpoint().signalEngineOwnerAvailable(low.getPriority());
            Assertions.assertFalse(equal.isAvailable(), "equal priority cannot evict this owner");
            Assertions.assertFalse(ordinary.isAvailable(), "no slot was released by handoff");
            Assertions.assertTrue(preemptive.isAvailable(), "the busy worker now has an engine-owned victim");
            Mockito.verify(wake).run();
            preemptive.removeListener(wake);
        } finally {
            registry.close();
        }
    }

    @Test
    void admissionSummaryIsReusedAndTracksEngineOwnershipSeparatelyFromQueuedKv() {
        registerWorker("127.0.0.1", 10_000L, 10_000L);
        EndpointRegistry registry = decodeRegistry();
        try {
            DecodeEndpoint endpoint = decodeEndpoint(registry, "127.0.0.1:8080");
            DecodeEndpoint.AdmissionSummary empty = endpoint.admissionSummary();
            Assertions.assertSame(empty, endpoint.admissionSummary());
            try (var pin = endpoint.tryPinGeneration()) {
                var reservation = endpoint.reserve(pin, "42", 128L, 256L, 70);
                var queued = endpoint.admissionSummary();
                Assertions.assertNotSame(empty, queued);
                Assertions.assertSame(queued, endpoint.admissionSummary());
                Assertions.assertEquals(new DecodeEndpoint.CapacityRelease(1L, 128L, 256L),
                        queued.placementOccupancy(70));
                Assertions.assertEquals(DecodeEndpoint.CapacityRelease.NONE, queued.engineOccupancy(70));

                var acquired = endpoint.acquireDispatchPermit(reservation, new DecodeEndpoint.AdmissionCapacity(10L, 100L));
                Assertions.assertEquals(DecodeEndpoint.EngineDispatchPermitAcquireStatus.ACQUIRED, acquired.status());
                var dispatching = endpoint.admissionSummary();
                Assertions.assertNotSame(queued, dispatching);
                Assertions.assertEquals(queued.placementOccupancy(70), dispatching.engineOccupancy(70));
                Assertions.assertEquals(DecodeEndpoint.CapacityRelease.NONE, queued.engineOccupancy(70),
                        "a published summary must remain immutable after ownership changes");
                Assertions.assertTrue(acquired.permit().release());
                endpoint.release(reservation, DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK);
                Assertions.assertEquals(DecodeEndpoint.CapacityRelease.NONE, endpoint.admissionSummary().placementOccupancy(70));
            }
        } finally {
            registry.close();
        }
    }

    @Test
    void should_handle_empty_worker_map_when_no_workers_available() {
        EndpointRegistry emptyRegistry = StrategyTestSupport.endpointRegistry(configService);
        WorkerDirectory engineWorkerStatus = new WorkerDirectory(emptyRegistry);
        DecodeSelector decodeSelector = new DecodeSelector(
                engineWorkerStatus);

        BalanceContext balanceContext = context(1_000, 1_000L);

        ServerStatus status = selectStatus(
                decodeSelector, balanceContext, RoleType.DECODE, null);

        Assertions.assertNull(status);
    }

    @Test
    void retriesOneCaptureConflictBeforePublishingTheSelection() {
        registerWorker("127.0.0.1", 10_000, 9_000);
        registerWorker("127.0.0.2", 10_000, 9_000);
        EndpointRegistry registry = decodeRegistry();
        WorkerDirectory actual = new WorkerDirectory(registry);
        Map<String, DecodeEndpoint.DecodeRoutingView> views = new HashMap<>();
        for (DecodeEndpoint.DecodeRoutingView view
                : actual.decodeRoutingSnapshot(null)) {
            views.put(view.address(), view);
        }
        DecodeEndpoint.DecodeRoutingView stale = views.get("127.0.0.1:8080");
        DecodeEndpoint.DecodeRoutingView replacement =
                views.get("127.0.0.2:8080");
        WorkerEndpoint.GenerationPin replacementPin =
                Mockito.mock(WorkerEndpoint.GenerationPin.class);
        Mockito.when(replacementPin.endpoint()).thenReturn(
                decodeEndpoint(registry, replacement.address()));
        Mockito.when(replacementPin.generationId()).thenReturn(
                replacement.generationId());
        WorkerDirectory racing = Mockito.mock(WorkerDirectory.class);
        Mockito.when(racing.decodeRoutingSnapshot(null))
                .thenReturn(List.of(stale))
                .thenReturn(List.of(replacement));
        Mockito.when(racing.captureDecodeGeneration(stale)).thenReturn(null);
        Mockito.when(racing.captureDecodeGeneration(replacement))
                .thenReturn(replacementPin);

        PlacementResult<SelectedRole, RoleType> result =
                new DecodeSelector(racing).select(
                        DecodeBinding.capture(context(1_000, 1_001L)), null);

        Assertions.assertEquals(PlacementResult.Status.SUCCESS, result.status());
        SelectedRole selected = result.value();
        Assertions.assertEquals(
                "127.0.0.2", selected.serverStatus().getServerIp());
        Mockito.verify(replacementPin, Mockito.never()).close();
        selected.close();
        Mockito.verify(replacementPin).close();
        Mockito.verify(racing, Mockito.times(2)).decodeRoutingSnapshot(null);
        Mockito.verify(racing).captureDecodeGeneration(stale);
        Mockito.verify(racing).captureDecodeGeneration(replacement);
    }

    @ParameterizedTest
    @ValueSource(strings = {"kvcache_used_ratio", "running_size",
            "running_size / max_running_size + kvcache_used_ratio"})
    void equalCostsRotateAcrossEveryTiedWorker(String expression) {
        configureCost(expression);
        registerWorker("127.0.0.1", 10_000, 9_000);
        registerWorker("127.0.0.2", 10_000, 9_000);
        registerWorker("127.0.0.3", 10_000, 9_000);
        DecodeSelector strategy = availableStrategy(decodeRegistry());
        Map<String, Integer> counts = new HashMap<>();
        for (int i = 0; i < 12; i++) {
            ServerStatus selected = selectStatus(strategy, context(1_000L, 1_000L + i),
                    RoleType.DECODE, null);
            counts.merge(selected.getServerIp(), 1, Integer::sum);
        }
        Assertions.assertEquals(Map.of("127.0.0.1", 4, "127.0.0.2", 4, "127.0.0.3", 4), counts);
    }

    @Test
    void should_handle_group_selection_when_group_parameter_provided() {
        WorkerStatus worker1 = createWorkerStatus("127.0.0.1", "group-a");

        decodeStatuses.put("127.0.0.1:8080", worker1);

        DecodeSelector decodeSelector = availableStrategy(decodeRegistry());
        BalanceContext balanceContext = context(1_000, 1_000L);

        ServerStatus status = selectStatus(
                decodeSelector, balanceContext, RoleType.DECODE, "group-a");

        Assertions.assertTrue(status.isSuccess());
        Assertions.assertEquals("127.0.0.1", status.getServerIp());
    }

    @ParameterizedTest
    @CsvSource(value = {
            "kvcache_used_ratio | 127.0.0.1",
            "kvcache_used / kvcache_capacity | 127.0.0.1",
            "running_size | 127.0.0.2",
            "running_size / max_running_size + 2 * kvcache_used_ratio | 127.0.0.1",
            "2 * running_size / max_running_size + kvcache_used_ratio | 127.0.0.2",
            "pow(running_size / max_running_size, 2) + kvcache_used_ratio | 127.0.0.1"
    }, delimiter = '|')
    void costFormulaSupportsPureWeightedAndNonlinearLoadCosts(String expression, String expectedIp) {
        configureCost(expression);
        registerWorker("127.0.0.1", 10_000, 9_500);
        registerWorker("127.0.0.2", 10_000, 8_500);
        EndpointRegistry registry = decodeRegistry();
        reserveQueued(decodeEndpoint(registry, "127.0.0.1:8080"), 91L, 0L, 0L, 50);
        reserveQueued(decodeEndpoint(registry, "127.0.0.1:8080"), 92L, 0L, 0L, 50);
        reserveQueued(decodeEndpoint(registry, "127.0.0.2:8080"), 93L, 0L, 0L, 50);
        // The fixed request cap is 10: running ratios are .2/.1, KV ratios .05/.15.
        DecodeSelector strategy = availableStrategy(registry);
        for (int i = 0; i < 10; i++) {
            ServerStatus selected = selectStatus(strategy, context(1_000L, 1_000L + i),
                    RoleType.DECODE, null);
            Assertions.assertEquals(expectedIp, selected.getServerIp());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"kvcache_used_ratio", "running_size",
            "running_size / max_running_size + kvcache_used_ratio"})
    void roundRobinRetainsTheCompleteMinimumCostFleet(String expression) {
        configureCost(expression);
        for (int i = 1; i <= 16; i++) {
            registerWorker("127.0.0." + i, 1_000_000, 900_000);
        }
        registerWorker("127.0.0.17", 1_000_000, 800_000);
        EndpointRegistry registry = decodeRegistry();
        reserveQueued(decodeEndpoint(registry, "127.0.0.17:8080"), 91L, 0L, 0L, 50);
        DecodeSelector strategy = availableStrategy(registry);
        java.util.Set<String> selected = new java.util.HashSet<>();
        for (int i = 0; i < 16; i++) {
            selected.add(selectStatus(strategy, context(1L, 10_000L + i),
                    RoleType.DECODE, null).getServerIp());
        }
        Assertions.assertEquals(16, selected.size());
        Assertions.assertFalse(selected.contains("127.0.0.17"));
    }

    @Test
    void defaultCostUsesKvUsageRatioAcrossDifferentWorkerCapacities() {
        var estimator = configService.loadBalanceConfig().getRouter().getRoles().getDecode().getCostEstimator();
        Assertions.assertEquals("kvcache_used_ratio", estimator.getExpression());
        registerWorker("127.0.0.1", 1_000L, 500L);
        registerWorker("127.0.0.2", 10_000L, 9_000L);

        ServerStatus selected = selectStatus(availableStrategy(decodeRegistry()), context(100L, 1_001L),
                RoleType.DECODE, null);

        Assertions.assertEquals("127.0.0.2", selected.getServerIp(),
                "10% KV usage is cheaper than 50%, despite using more absolute tokens");
    }

    @Test
    void cacheCostIncludesExpectedLocalReservationsBeyondTheHardPromptReservation() {
        registerWorker("127.0.0.1", 10_000L, 9_500L);
        registerWorker("127.0.0.2", 10_000L, 8_500L);
        EndpointRegistry registry = decodeRegistry();
        DecodeEndpoint endpoint = decodeEndpoint(registry, "127.0.0.1:8080");
        reserveQueued(endpoint, 91L, 100L, 2_000L, 50);
        Assertions.assertEquals(100L, endpoint.routingView().inflightHardKv());
        Assertions.assertEquals(2_500L, endpoint.routingView().realKvUsed());

        ServerStatus selected = selectStatus(availableStrategy(registry), context(100L, 1_001L),
                RoleType.DECODE, null);

        Assertions.assertEquals("127.0.0.2", selected.getServerIp());
    }

    @Test
    void cacheCostKeepsUsageRatiosAboveOneDistinctForBusyWorkers() {
        registerWorker("127.0.0.1", 1_000L, 100L);
        registerWorker("127.0.0.2", 1_000L, 100L);
        EndpointRegistry registry = decodeRegistry();
        reserveQueued(decodeEndpoint(registry, "127.0.0.1:8080"), 91L, 0L, 1_200L, 50);
        reserveQueued(decodeEndpoint(registry, "127.0.0.2:8080"), 92L, 0L, 200L, 50);
        DecodeSelector strategy = availableStrategy(registry);
        for (int i = 0; i < 4; i++) {
            Assertions.assertEquals("127.0.0.2", selectStatus(strategy, context(100L, 1_001L + i),
                    RoleType.DECODE, null).getServerIp(), "110% KV usage must remain cheaper than 210%");
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"1 / running_size", "sqrt(running_size - 1)"})
    void nonFiniteCostIsSkippedWhenAnotherWorkerHasAFiniteCost(String expression) {
        configureCost(expression);
        registerWorker("127.0.0.1", 10_000L, 10_000L);
        registerWorker("127.0.0.2", 10_000L, 10_000L);
        EndpointRegistry registry = decodeRegistry();
        reserveQueued(decodeEndpoint(registry, "127.0.0.2:8080"), 91L, 0L, 0L, 50);

        ServerStatus selected = selectStatus(availableStrategy(registry), context(100L, 1_001L),
                RoleType.DECODE, null);

        Assertions.assertEquals("127.0.0.2", selected.getServerIp());
    }

    @ParameterizedTest
    @ValueSource(strings = {"1 / running_size", "sqrt(running_size - 1)"})
    void allNonFiniteCostsFailExplicitlyInsteadOfWaitingForCapacity(String expression) {
        configureCost(expression);
        registerWorker("127.0.0.1", 10_000L, 10_000L);
        registerWorker("127.0.0.2", 10_000L, 10_000L);
        DecodeSelector strategy = availableStrategy(decodeRegistry());

        IllegalStateException error = Assertions.assertThrows(IllegalStateException.class,
                () -> strategy.select(DecodeBinding.capture(context(100L, 1_001L)), null));

        Assertions.assertTrue(error.getMessage().contains("Decode cost formula produced no finite score"));
    }

    @Test
    void unnormalizedRunningSizeFormulaDoesNotRequireAnEngineRequestCap() {
        var decode = configService.loadBalanceConfig().getRouter().getRoles().getDecode();
        decode.getCostEstimator().setExpression("running_size");
        decode.getAvailability().setMaxEngineRequests(-1L);
        registerWorker("127.0.0.1", 10_000L, 10_000L);
        registerWorker("127.0.0.2", 10_000L, 10_000L);
        EndpointRegistry registry = decodeRegistry();
        reserveQueued(decodeEndpoint(registry, "127.0.0.1:8080"), 91L, 0L, 0L, 50);

        ServerStatus selected = selectStatus(availableStrategy(registry), context(100L, 1_001L),
                RoleType.DECODE, null);

        Assertions.assertEquals("127.0.0.2", selected.getServerIp());
    }

    @Test
    void runningCostChoosesTheCheapestWorkerWhenAllWorkersAreBusy() {
        configureCost("running_size / max_running_size");
        registerWorker("127.0.0.1", 1_000L, 100L);
        registerWorker("127.0.0.2", 1_000L, 100L);
        EndpointRegistry registry = decodeRegistry();
        reserveQueued(decodeEndpoint(registry, "127.0.0.1:8080"), 91L, 0L, 0L, 50);
        reserveQueued(decodeEndpoint(registry, "127.0.0.1:8080"), 92L, 0L, 0L, 50);
        reserveQueued(decodeEndpoint(registry, "127.0.0.2:8080"), 93L, 0L, 0L, 50);
        DecodeSelector strategy = availableStrategy(registry);
        for (int i = 0; i < 4; i++) {
            Assertions.assertEquals("127.0.0.2", selectStatus(strategy, context(100L, 1_001L + i),
                    RoleType.DECODE, null).getServerIp());
        }
    }

    @Test
    void runningCostIncludesConfirmedEngineRequestsAndAllLocalReservations() {
        configureCost("running_size / max_running_size");
        WorkerStatus confirmed = registerWorker("127.0.0.1", 10_000L, 9_000L);
        var response = StrategyTestSupport.response(RoleType.DECODE, true, 9_000L, 10_000L,
                confirmed.appliedStatusCursor().statusVersion() + 1L);
        response.setRunningTaskInfo(Map.of(
                "81", task(81L, TaskPhase.KV_ALLOCATED),
                "82", task(82L, TaskPhase.RUNNING)));
        StrategyTestSupport.publish(confirmed, response);
        registerWorker("127.0.0.2", 10_000L, 9_000L);
        EndpointRegistry registry = decodeRegistry();
        DecodeEndpoint local = decodeEndpoint(registry, "127.0.0.2:8080");
        reservePinned(local, 91L, 0L, 0L, 50);
        Assertions.assertEquals(2, decodeEndpoint(registry, "127.0.0.1:8080").routingView().totalLoad());
        DecodeSelector strategy = availableStrategy(registry);
        for (int i = 0; i < 4; i++) {
            Assertions.assertEquals("127.0.0.2", selectStatus(strategy, context(100L, 1_001L + i),
                    RoleType.DECODE, null).getServerIp());
        }

        reserveQueued(local, 92L, 0L, 0L, 50);
        reserveQueued(local, 93L, 0L, 0L, 50);
        Assertions.assertEquals(1, local.routingView().engineLoad());
        Assertions.assertEquals(3, local.routingView().totalLoad());
        for (int i = 0; i < 4; i++) {
            Assertions.assertEquals("127.0.0.1", selectStatus(strategy, context(100L, 2_001L + i),
                    RoleType.DECODE, null).getServerIp(),
                    "queued reservations count toward running cost before they face the Engine");
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void availabilityPrefersDispatchCapacityEvenWhenQueuedCostIsHigher(boolean direct) {
        configureCost("running_size / max_running_size");
        if (direct) {
            configService.loadBalanceConfig().setScheduler(SchedulerConfig.direct());
        }
        configService.loadBalanceConfig().getRouter().getRoles().getDecode()
                .getAvailability().setMaxEngineRequests(1L);
        registerWorker("127.0.0.1", 10_000L, 10_000L);
        registerWorker("127.0.0.2", 10_000L, 10_000L);
        EndpointRegistry registry = decodeRegistry();
        reservePinned(decodeEndpoint(registry, "127.0.0.1:8080"), 91L, 0L, 0L, 50);
        reserveQueued(decodeEndpoint(registry, "127.0.0.2:8080"), 92L, 0L, 0L, 50);
        reserveQueued(decodeEndpoint(registry, "127.0.0.2:8080"), 93L, 0L, 0L, 50);

        ServerStatus selected = selectStatus(availableStrategy(registry), context(100L, 1_001L),
                RoleType.DECODE, null);

        Assertions.assertEquals("127.0.0.2", selected.getServerIp());
    }

    @ParameterizedTest
    @ValueSource(strings = {"kvcache_used_ratio", "running_size"})
    void should_skip_worker_with_insufficient_kv_cache_capacity(String expression) {
        configureCost(expression);
        configService.loadBalanceConfig().setScheduler(SchedulerConfig.direct());
        registerWorker("127.0.0.1", 1_000, 100);
        registerWorker("127.0.0.2", 1_000, 800);
        EndpointRegistry registry = decodeRegistry();
        reserveQueued(decodeEndpoint(registry, "127.0.0.2:8080"), 91L, 0L, 0L, 50);
        DecodeSelector decodeSelector = availableStrategy(registry);
        BalanceContext balanceContext = context(500, 2_000L);

        ServerStatus status = selectStatus(
                decodeSelector, balanceContext, RoleType.DECODE, null);

        Assertions.assertTrue(status.isSuccess());
        Assertions.assertEquals("127.0.0.2", status.getServerIp());
    }

    @Test
    void should_return_error_when_all_workers_kv_insufficient() {
        configService.loadBalanceConfig().setScheduler(SchedulerConfig.direct());
        registerWorker("127.0.0.1", 1_000, 50);
        registerWorker("127.0.0.2", 1_000, 100);
        DecodeSelector decodeSelector = availableStrategy(decodeRegistry());
        BalanceContext balanceContext = context(200, 3_000L);

        ServerStatus status = selectStatus(
                decodeSelector, balanceContext, RoleType.DECODE, null);

        Assertions.assertNull(status);
    }

    @ParameterizedTest
    @ValueSource(strings = {"kvcache_used_ratio", "running_size"})
    void queueRejectsSequenceBeyondEveryKnownPhysicalCapacity(String expression) {
        configureCost(expression);
        registerWorker("127.0.0.1", 128L, 128L);
        registerWorker("127.0.0.2", 256L, 256L);
        DecodeSelector strategy = availableStrategy(decodeRegistry());
        BalanceContext context = context(257L, 3_050L);
        context.getRequest().setMaxNewTokens(1);

        PlacementResult<SelectedRole, RoleType> result = strategy.select(
                DecodeBinding.capture(context), null);

        Assertions.assertEquals(PlacementResult.Status.REJECTED, result.status());
        Assertions.assertTrue(result.failure().getErrorMessage().contains("demand=258"));
        Assertions.assertTrue(result.failure().getErrorMessage().contains("maximum=230"));
    }

    @Test
    void unknownPhysicalCapacityDoesNotBecomeATerminalRejection() {
        registerWorker("127.0.0.1", 0L, 0L);
        DecodeSelector strategy = availableStrategy(decodeRegistry());

        PlacementResult<SelectedRole, RoleType> result = strategy.select(
                DecodeBinding.capture(context(1_000_000L, 3_051L)), null);

        Assertions.assertEquals(PlacementResult.Status.SUCCESS, result.status());
        result.value().close();
    }

    @ParameterizedTest
    @ValueSource(strings = {"kvcache_used_ratio", "running_size",
            "running_size / max_running_size + kvcache_used_ratio"})
    void unknownKvCapacityDoesNotProduceAnUnselectableCost(String expression) {
        configureCost(expression);
        registerWorker("127.0.0.1", 0L, 0L);
        registerWorker("127.0.0.2", 10_000L, 9_000L);
        EndpointRegistry registry = decodeRegistry();
        reserveQueued(decodeEndpoint(registry, "127.0.0.2:8080"), 91L, 0L, 0L, 50);

        ServerStatus selected = selectStatus(availableStrategy(registry), context(100L, 3_052L),
                RoleType.DECODE, null);

        Assertions.assertEquals("127.0.0.1", selected.getServerIp());
    }

    @Test
    void queuePlanningSelectsExactEndpointWithoutTakingCapacity() {
        registerWorker("127.0.0.1", 1_000, 1_000);
        EndpointRegistry registry = decodeRegistry();
        DecodeEndpoint endpoint = decodeEndpoint(
                registry, "127.0.0.1:8080");
        reserveQueued(endpoint, 1L, 400, 700, 50);
        reserveQueued(endpoint, 2L, 400, 700, 50);

        Assertions.assertTrue(endpoint.routingView().realKvUsed()
                > new DecodeEndpoint.AdmissionCapacity(0L, 90L).kvBudget(endpoint.routingView().totalKv()));
        Assertions.assertEquals(0L, endpoint.routingView().engineFacingKvUsed());

        DecodeSelector strategy = new DecodeSelector(
                new WorkerDirectory(registry));

        BalanceContext context = context(100, 3L);
        Request request = context.getRequest();

        PlacementResult<SelectedRole, RoleType> fifoPlacement = strategy.select(
                DecodeBinding.capture(context), null);
        Assertions.assertEquals(
                PlacementResult.Status.SUCCESS, fifoPlacement.status());
        SelectedRole fifoSelection = fifoPlacement.value();
        ServerStatus fifoResult = fifoSelection.serverStatus();
        Assertions.assertTrue(fifoResult.isSuccess());
        Assertions.assertEquals(request.getRequestId(), fifoResult.getRequestId());
        Assertions.assertFalse(endpoint.resourceSnapshot().isQueued("3"),
                "selection must not mutate Decode reservation ownership");
        fifoSelection.close();

        QueueOrderingConfig preemptiveOrdering =
                QueueOrderingConfig.priority();
        preemptiveOrdering.setPreemption(preemption());
        configService.loadBalanceConfig().queueScheduler()
                .setOrdering(preemptiveOrdering);
        request.setRequestId("4");
        PlacementResult<SelectedRole, RoleType> priorityPlacement =
                strategy.select(DecodeBinding.capture(context), null);
        Assertions.assertEquals(
                PlacementResult.Status.SUCCESS, priorityPlacement.status());
        Assertions.assertFalse(endpoint.resourceSnapshot().isQueued("4"),
                "priority planning must leave capacity acquisition to commit");
        priorityPlacement.value().close();
    }

    @Test
    void runningCostPrefersReadyWorkersBeforeCheaperBusyWorkers() {
        configureCost("running_size / max_running_size");
        registerWorker("127.0.0.1", 1_000, 200);
        registerWorker("127.0.0.2", 1_000, 1_000);
        EndpointRegistry registry = decodeRegistry();
        // The cheaper endpoint cannot fit this request, so readiness must win.
        reserveQueued(
                decodeEndpoint(registry, "127.0.0.2:8080"),
                91L, 0L, 0L, 50);
        DecodeSelector strategy = availableStrategy(registry);
        BalanceContext context = context(300L, 5L);

        ServerStatus selected = selectStatus(
                strategy, context, RoleType.DECODE, null);

        Assertions.assertNotNull(selected);
        Assertions.assertEquals("127.0.0.2", selected.getServerIp(),
                "routing must project this request through the exact Decode gate");
    }

    @ParameterizedTest
    @EnumSource(QueuePolicy.class)
    void queueSelectsFeasibleEndpointsBeforeWaitingForTransientCapacity(QueuePolicy policy) {
        configureQueue(policy);
        configureCost("running_size / max_running_size");
        registerWorker("127.0.0.1", 1000, 100);
        registerWorker("127.0.0.2", 1000, 100);
        EndpointRegistry registry = decodeRegistry();
        DecodeSelector strategy = availableStrategy(registry);
        Map<String, Integer> counts = new HashMap<>();
        for (int index = 0; index < 10; index++) {
            long requestId = 123L + index;
            PlacementResult<SelectedRole, RoleType> result = strategy.select(
                    DecodeBinding.capture(context(100L, requestId)), null);
            Assertions.assertEquals(PlacementResult.Status.SUCCESS, result.status());
            try (SelectedRole selected = result.value()) {
                counts.merge(selected.serverStatus().getServerIp(), 1, Integer::sum);
                Assertions.assertFalse(decodeEndpoint(registry,
                        selected.serverStatus().getServerIp() + ":8080")
                        .resourceSnapshot().isQueued(String.valueOf(requestId)), "selection cannot claim capacity");
            }
        }
        Assertions.assertEquals(Map.of("127.0.0.1", 5, "127.0.0.2", 5), counts);
    }

    @ParameterizedTest
    @EnumSource(QueuePolicy.class)
    void waitingDoesNotMakePhysicallyImpossibleEndpointsEligible(QueuePolicy policy) {
        configureQueue(policy);
        configureCost("running_size / max_running_size");
        registerWorker("127.0.0.1", 100L, 100L);
        registerWorker("127.0.0.2", 1000L, 0L);
        EndpointRegistry registry = decodeRegistry();
        reserveQueued(decodeEndpoint(registry, "127.0.0.2:8080"), 91L, 0L, 0L, 50);
        DecodeSelector strategy = availableStrategy(registry);
        for (long requestId = 200L; requestId < 204L; requestId++) {
            ServerStatus selected = selectStatus(strategy, context(200L, requestId), RoleType.DECODE, null);
            Assertions.assertNotNull(selected);
            Assertions.assertEquals("127.0.0.2", selected.getServerIp());
        }
    }

    private enum QueuePolicy { FIFO, PRIORITY, PREEMPTIVE }

    private void configureQueue(QueuePolicy policy) {
        QueueOrderingConfig ordering = policy == QueuePolicy.FIFO
                ? new QueueOrderingConfig() : QueueOrderingConfig.priority();
        if (policy == QueuePolicy.PRIORITY) { ordering.setPreemption(null); }
        if (policy == QueuePolicy.PREEMPTIVE) { ordering.setPreemption(preemption()); }
        configService.loadBalanceConfig().queueScheduler().setOrdering(ordering);
    }

    private static PreemptionConfig preemption() {
        PreemptionConfig config = new PreemptionConfig();
        config.setAllowedVictimStages(EnumSet.of(VictimStage.DECODE_RESERVED));
        return config;
    }

    @Test
    void cacheCostKeepsZeroKvReservationsTiedAcrossWorkers() {
        registerWorker("127.0.0.1", 1_000, 1_000);
        registerWorker("127.0.0.2", 1_000, 1_000);
        EndpointRegistry registry = decodeRegistry();
        reserveQueued(
                decodeEndpoint(registry, "127.0.0.2:8080"),
                91L, 0L, 0L, 50);
        DecodeSelector strategy = availableStrategy(registry);
        BalanceContext context = context(0L, 30_000L);
        int lowerLoadSelections = 0;
        int higherLoadSelections = 0;

        for (int index = 0; index < 20; index++) {
            context.getRequest().setRequestId(String.valueOf(30_000L + index));
            ServerStatus selected = selectStatus(
                    strategy, context, RoleType.DECODE, null);
            if ("127.0.0.1".equals(selected.getServerIp())) {
                lowerLoadSelections++;
            } else {
                higherLoadSelections++;
            }
        }

        Assertions.assertEquals(10, lowerLoadSelections);
        Assertions.assertEquals(10, higherLoadSelections);
    }

    @Test
    void highLoadRemainsAdmissibleBelowTheConfiguredCapacity() {
        WorkerStatus worker = createWorkerStatus("127.0.0.1");
        setKv(worker, 10_000, 10_000);
        decodeStatuses.put("127.0.0.1:8080", worker);

        EndpointRegistry registry = createDecodeRegistry(decodeStatuses);
        DecodeEndpoint endpoint = decodeEndpoint(registry, "127.0.0.1:8080");
        for (int i = 0; i < 6; i++) {
            reservePinned(endpoint, 400L + i, 0, 0, 50);
        }

        DecodeSelector strategy = availableStrategy(registry);

        Request request = new Request();
        request.setSeqLen(1);
        request.setRequestId("500");
        BalanceContext context = new BalanceContext(configService.loadBalanceConfig());
        context.setRequest(request);

        ServerStatus status = selectStatus(
                strategy, context, RoleType.DECODE, null);
        Assertions.assertTrue(status.isSuccess());
        Assertions.assertEquals("127.0.0.1", status.getServerIp());
    }

    @Test
    void fullOutputDemandCannotWaitForeverBehindAnImpossibleKvBudget() {
        registerWorker("127.0.0.1", 10_000L, 10_000L);
        BalanceContext context = context(500L, 991L);
        context.getRequest().setMaxNewTokens(10_000);
        Assertions.assertEquals(PlacementResult.Status.REJECTED,
                availableStrategy(decodeRegistry()).select(DecodeBinding.capture(context), null).status());
    }

    @ParameterizedTest
    @CsvSource({"-1,64,64", "64,-1,64", "32,64,32"})
    void normalizedLoadPrefersLessLoadedWorkerForSelectionAndDispatch(
            long maxEngineRequests, long maxRunningStreamSize, long expectedDenominator) {
        configureCost("1.0 * running_size / max_running_size ");
        var availability = configService.loadBalanceConfig().getRouter().getRoles().getDecode().getAvailability();
        availability.setMaxEngineRequests(maxEngineRequests);
        availability.setMaxKvUsagePercent(-1L);
        availability.setMaxRunningStreamSize(maxRunningStreamSize);
        registerWorker("127.0.0.1", 512L, 512L);
        registerWorker("127.0.0.2", 512L, 512L);
        var registry = decodeRegistry();
        try {
            reservePinned(decodeEndpoint(registry, "127.0.0.1:8080"), 50L, 0L, 0L, 50);
            var request = DecodeBinding.capture(context(100L, 51L));
            Assertions.assertEquals(expectedDenominator, request.capacity().costMaxRunningSize());
            var selector = availableStrategy(registry);
            var placement = selector.select(request, null);
            Assertions.assertEquals(PlacementResult.Status.SUCCESS, placement.status());
            try (var selected = placement.value()) {
                Assertions.assertEquals("127.0.0.2", selected.serverStatus().getServerIp());
            }
            var attempt = selector.tryDispatch(request, null, false);
            Assertions.assertTrue(attempt.accepted());
            var grant = attempt.value();
            Assertions.assertEquals("127.0.0.2", grant.status().getServerIp());
            grant.permit().release();
            grant.endpoint().release(grant.reservation(), DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK);
        } finally {
            registry.close();
        }
    }

    @Test
    void runningOnlyDispatchAcceptsDemandBeyondWorkerKvBudget() {
        var availability = configService.loadBalanceConfig().getRouter().getRoles().getDecode().getAvailability();
        availability.setMaxEngineRequests(-1L);
        availability.setMaxKvUsagePercent(-1L);
        availability.setMaxRunningStreamSize(1L);
        registerWorker("127.0.0.1", 512L, 0L);
        EndpointRegistry registry = decodeRegistry();
        try {
            var selector = availableStrategy(registry);
            var request = DecodeBinding.capture(context(1024L, 992L));
            var placement = selector.select(request, null);
            Assertions.assertEquals(PlacementResult.Status.SUCCESS, placement.status());
            placement.value().close();

            var attempt = selector.tryDispatch(request, null, false);
            Assertions.assertTrue(attempt.accepted());
            var grant = attempt.value();
            Assertions.assertTrue(grant.permit().release());
            Assertions.assertTrue(grant.endpoint().release(grant.reservation(),
                    DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK).released());
        } finally {
            registry.close();
        }
    }

    @ParameterizedTest
    @ValueSource(longs = {-2L, 0L, 101L})
    void invalidKvPercentageFailsBeforeWorkerSelection(long percent) {
        configService.loadBalanceConfig().getRouter().getRoles().getDecode()
                .getAvailability().setMaxKvUsagePercent(percent);
        Assertions.assertThrows(IllegalArgumentException.class,
                () -> DecodeBinding.capture(context(1L, 992L)));
    }

    private void configureCost(String expression) {
        var decode = configService.loadBalanceConfig().getRouter().getRoles().getDecode();
        decode.getCostEstimator().setExpression(expression);
        decode.getAvailability().setMaxEngineRequests(10L);
    }

    private static TaskInfo task(long requestId, TaskPhase phase) {
        TaskInfo task = new TaskInfo();
        task.setRequestId(requestId);
        task.setPhase(phase);
        return task;
    }

    private static void setKv(
            WorkerStatus worker, long totalKv, long availableKv) {
        StrategyTestSupport.publish(worker, StrategyTestSupport.response(
                RoleType.DECODE, true, availableKv, totalKv,
                Math.max(1L, worker.appliedStatusCursor().statusVersion() + 1L)));
    }

    private static void reserveQueued(
            DecodeEndpoint endpoint,
            long requestId,
            long kvTokens,
            long expectedKvTokens,
            int priority) {
        try (var pin = endpoint.tryPinGeneration()) {
            endpoint.reserve(pin, String.valueOf(requestId), kvTokens, expectedKvTokens, priority);
        }
    }

    private static DecodeEndpoint decodeEndpoint(
            EndpointRegistry registry,
            String address) {
        return (DecodeEndpoint) registry.get(RoleType.DECODE, address);
    }

    /** Non-queued inflight reservation: each call raises engineLoad by one. */
    private static void reservePinned(
            DecodeEndpoint endpoint,
            long requestId,
            long kvTokens,
            long expectedKvTokens,
            int priority) {
        try (var pin = endpoint.tryPinGeneration()) {
            endpoint.reserveUnqueued(pin, String.valueOf(requestId), kvTokens, expectedKvTokens, priority);
        }
    }

    private static ServerStatus selectStatus(
            DecodeSelector strategy,
            BalanceContext context,
            RoleType role,
            String group) {
        PlacementResult<SelectedRole, RoleType> result =
                strategy.select(DecodeBinding.capture(context), group);
        if (result.status() != PlacementResult.Status.SUCCESS) {
            return null;
        }
        try (SelectedRole selected = result.value()) {
            return selected.serverStatus();
        }
    }
}
