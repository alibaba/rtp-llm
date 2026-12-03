package org.flexlb.balance.scheduler;

import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.eviction.EvictionManager;
import org.flexlb.balance.scheduler.RequestSlot.AdmissionHandle;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.VictimStage;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.EngineRpcService;
import org.flexlb.service.monitor.BatchSchedulerReporter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.NullSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BiConsumer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.isNull;
import static org.mockito.Mockito.after;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.timeout;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Checks request scheduling priority, capacity waiting and progress across blocked placements.
 */
class RequestSchedulerTest {
    @ParameterizedTest
    @ValueSource(
            strings = {
                "prefill-only",
                "one-token",
                "beam",
                "variable-beam",
                "multiple-sequences",
                "pd-disabled",
                "prompt-logits",
                "multimodal"
            })
    void requestsThatCannotUseBatchAdmissionRetainQueueAdmission(String kind) {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        ConfigService service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        BalanceContext context = RequestLifecycleTestSupport.context(config, 919L);
        var input = EngineRpcService.GenerateInputPB.newBuilder();
        var generation =
                input.getGenerateConfigBuilder()
                        .setCanUsePdSeparation(true)
                        .setMaxNewTokens(8)
                        .setNumBeams(1)
                        .setNumReturnSequences(1);
        switch (kind) {
            case "prefill-only" -> generation.setMaxNewTokens(0).setPrefillOnly(true);
            case "one-token" -> generation.setMaxNewTokens(1);
            case "beam" -> generation.setNumBeams(2);
            case "variable-beam" -> generation.addVariableNumBeams(1).addVariableNumBeams(2);
            case "multiple-sequences" -> generation.setNumReturnSequences(2);
            case "pd-disabled" -> generation.setCanUsePdSeparation(false);
            case "prompt-logits" -> generation.setReturnPromptLogits(true);
            case "multimodal" -> input.getMultimodalTokenLayoutBuilder();
            default -> throw new AssertionError(kind);
        }
        context.setGenerateInputPb(input.build().toByteString());
        context.getRequest().setMaxNewTokens(generation.getMaxNewTokens());
        context.getRequest().setNumBeams(generation.getNumBeams());
        var future = new CompletableFuture<Response>();
        when(lifecycle.register(context)).thenReturn(future);
        when(lifecycle.claimAdmissionHandle(context.getRequestId(), future))
                .thenReturn(mock(AdmissionHandle.class));
        when(router.select(context, null))
                .thenReturn(PlacementResult.blocked(new PlacementKey(RoleType.PREFILL, null)));
        var scheduler =
                new RequestScheduler(
                        service,
                        router,
                        mock(EndpointRegistry.class),
                        mock(BatchSchedulerReporter.class),
                        mock(EvictionManager.class),
                        lifecycle,
                        new PlacementAvailability());
        try {
            assertSame(future, scheduler.submit(context));
            verify(router, timeout(1_000)).select(context, null);
            verify(router, never()).select(context);
            assertTrue(BatchDeliveryStrategy.requiresClientRoute(context));
            assertFalse(future.isDone());
            assertEquals(1, scheduler.getQueuedRequestCount());
        } finally {
            scheduler.closePlacement();
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void vitOnlyDoesNotRegisterOrQueueAndSameIdCanLaterSchedulePd(boolean queue) {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        if (!queue) {
            config.setScheduler(org.flexlb.config.SchedulerConfig.direct());
        }
        ConfigService service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        EndpointRegistry endpoints = mock(EndpointRegistry.class);
        BalanceContext vision = RequestLifecycleTestSupport.context(config, 918L);
        vision.getRequest().setVitRouteOnly(true);
        Response selected = new Response();
        selected.setSuccess(true);
        when(router.routeVit(vision)).thenReturn(selected);
        RequestScheduler scheduler =
                new RequestScheduler(
                        service,
                        router,
                        endpoints,
                        mock(BatchSchedulerReporter.class),
                        mock(EvictionManager.class),
                        lifecycle,
                        new PlacementAvailability());
        try {
            if (queue) {
                verify(lifecycle).attachGlobalQueue(any());
            }
            assertSame(selected, scheduler.submit(vision).join());
            org.mockito.Mockito.verifyNoMoreInteractions(lifecycle);
            org.mockito.Mockito.verifyNoInteractions(endpoints);
            verify(router, never()).select(any());
            verify(router, never()).select(any(), any());

            BalanceContext pd = RequestLifecycleTestSupport.context(config, 918L);
            CompletableFuture<Response> pdFuture = new CompletableFuture<>();
            when(lifecycle.register(pd)).thenReturn(pdFuture);
            when(lifecycle.claimAdmissionHandle("918", pdFuture))
                    .thenReturn(mock(AdmissionHandle.class));
            when(router.select(pd))
                    .thenReturn(PlacementResult.blocked(new PlacementKey(RoleType.PREFILL, null)));
            when(router.select(pd, null))
                    .thenReturn(PlacementResult.blocked(new PlacementKey(RoleType.PREFILL, null)));
            assertSame(pdFuture, scheduler.submit(pd));
            verify(lifecycle).register(pd);
            if (queue) {
                verify(router, timeout(500)).select(pd, null);
            } else {
                verify(router).select(pd);
            }
            pdFuture.complete(new Response());
        } finally {
            scheduler.closePlacement();
        }
    }

    @ParameterizedTest
    @NullSource
    @ValueSource(strings = {"healthy-group", "unavailable-group"})
    void unavailableRequestMustNotStopAHealthyFollowingRequest(String healthyGroup) {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        ConfigService service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        EndpointRegistry endpoints = mock(EndpointRegistry.class);
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        BalanceContext unavailable = RequestLifecycleTestSupport.context(config, 910001L);
        BalanceContext healthy = RequestLifecycleTestSupport.context(config, 910002L);
        CompletableFuture<Response> first = new CompletableFuture<>();
        CompletableFuture<Response> second = new CompletableFuture<>();
        when(lifecycle.register(unavailable)).thenReturn(first);
        when(lifecycle.register(healthy)).thenReturn(second);
        when(lifecycle.claimAdmissionHandle("910001", first))
                .thenReturn(mock(AdmissionHandle.class));
        when(lifecycle.claimAdmissionHandle("910002", second))
                .thenReturn(mock(AdmissionHandle.class));
        when(router.resolvePolicyGroup(unavailable)).thenReturn("unavailable-group");
        when(router.resolvePolicyGroup(healthy)).thenReturn(healthyGroup);
        when(router.select(unavailable, "unavailable-group"))
                .thenReturn(
                        PlacementResult.blocked(
                                new PlacementKey(RoleType.DECODE, "unavailable-group")));
        RouteAdmission healthyRoute = mock(RouteAdmission.class);
        when(router.select(healthy, healthyGroup))
                .thenReturn(PlacementResult.success(healthyRoute));
        when(healthyRoute.tryEnqueue(healthy, second, lifecycle))
                .thenReturn(PlacementResult.success(mock(ScheduledRequest.class)));
        RequestScheduler scheduler =
                new RequestScheduler(
                        service,
                        router,
                        endpoints,
                        mock(BatchSchedulerReporter.class),
                        mock(EvictionManager.class),
                        lifecycle,
                        new PlacementAvailability());
        try {
            scheduler.submit(unavailable);
            verify(router, timeout(500)).select(unavailable, "unavailable-group");
            scheduler.submit(healthy);
            verify(router, timeout(500)).select(healthy, healthyGroup);
            verify(healthyRoute, timeout(500)).tryEnqueue(healthy, second, lifecycle);
        } finally {
            first.complete(new Response());
            second.complete(new Response());
            scheduler.closePlacement();
        }
    }

    @Test
    void priorityRescueConsumesTheOriginalExactRoute() {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        SchedulingTestConfig.allowVictim(config, VictimStage.DECODE_RESERVED);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        EndpointRegistry endpointRegistry = mock(EndpointRegistry.class);
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        EvictionManager eviction = mock(EvictionManager.class);
        PlacementAvailability availability = new PlacementAvailability();

        BalanceContext context = context(config, 897L, 90);
        CompletableFuture<Response> future = new CompletableFuture<>();
        when(lifecycle.register(context)).thenReturn(future);
        when(lifecycle.claimAdmissionHandle("897", future)).thenReturn(mock(AdmissionHandle.class));

        DecodeEndpoint selectedEndpoint = mock(DecodeEndpoint.class);
        when(selectedEndpoint.ipPort()).thenReturn("selected-decode:8080");
        RouteAdmission selectedRoute = mock(RouteAdmission.class);
        PlacementKey blocker = PlacementKey.exact(RoleType.DECODE, "g1", "selected-decode:8080");
        when(router.select(context, null)).thenReturn(PlacementResult.success(selectedRoute));
        when(selectedRoute.tryEnqueue(context, future, lifecycle))
                .thenReturn(PlacementResult.blocked(blocker));
        when(selectedRoute.blockedEndpoint()).thenReturn(selectedEndpoint);
        when(eviction.tryAdmit(context, future, selectedRoute, selectedEndpoint)).thenReturn(true);

        RequestScheduler scheduler =
                new RequestScheduler(
                        configService,
                        router,
                        endpointRegistry,
                        mock(BatchSchedulerReporter.class),
                        eviction,
                        lifecycle,
                        availability);
        try {
            scheduler.submit(context);

            verify(eviction, timeout(1_000))
                    .tryAdmit(context, future, selectedRoute, selectedEndpoint);
            verify(router, times(1)).select(context, null);
        } finally {
            future.complete(new Response());
            scheduler.closePlacement();
        }
    }

    @Test
    void nonBatchWaitsWhenEveryEngineRequestSlotIsOccupied() {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        SchedulingTestConfig.useFifoQueue(config);
        SchedulingTestConfig.useFixedWindowDecision(config);
        SchedulingTestConfig.useNonBatchDispatcher(config);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        EndpointRegistry endpointRegistry = mock(EndpointRegistry.class);
        AtomicInteger availableSlots = new AtomicInteger();
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        BalanceContext context = context(config, 899L);
        CompletableFuture<Response> future = new CompletableFuture<>();
        when(lifecycle.register(context)).thenReturn(future);
        when(lifecycle.claimAdmissionHandle("899", future)).thenReturn(mock(AdmissionHandle.class));
        RouteAdmission route = mock(RouteAdmission.class);
        PrefillEndpoint endpoint = mockPrefillEndpoint("127.0.0.1", 8000);
        when(route.blockedEndpoint()).thenReturn(endpoint);
        when(route.tryEnqueue(context, future, lifecycle))
                .thenReturn(
                        PlacementResult.blocked(
                                PlacementKey.exact(RoleType.PREFILL, "g1", "127.0.0.1:8000")));
        when(router.select(context, null))
                .thenReturn(
                        PlacementResult.success(route),
                        PlacementResult.rejected(
                                Response.buildErrorResponse(
                                        StrategyErrorType.NO_PREFILL_WORKER, null)));
        PlacementAvailability availability = new PlacementAvailability();
        RequestScheduler scheduler =
                new RequestScheduler(
                        configService,
                        router,
                        endpointRegistry,
                        mock(BatchSchedulerReporter.class),
                        mock(EvictionManager.class),
                        lifecycle,
                        availability);
        try {
            scheduler.submit(context);
            verify(route, timeout(1_000)).tryEnqueue(context, future, lifecycle);
            verify(router, after(100).times(1)).select(context, null);

            availableSlots.set(1);
            availability.capacityChanged(
                    PlacementKey.exact(RoleType.PREFILL, "g1", "127.0.0.1:8000"));
            verify(router, timeout(1_000).times(2)).select(context, null);
        } finally {
            scheduler.closePlacement();
        }
    }

    @Test
    void planningContinuesWithoutAnAvailablePrefillEndpoint() {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        SchedulingTestConfig.useFifoQueue(config);
        SchedulingTestConfig.useFixedWindowDecision(config).setMaxRequests(2);
        SchedulingTestConfig.useNonBatchDispatcher(config);
        config.queueScheduler().getDecision().setMaxCollectionWaitMs(0L);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        EndpointRegistry endpointRegistry = mock(EndpointRegistry.class);
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        BalanceContext context = context(config, 900L);
        CompletableFuture<Response> future = new CompletableFuture<>();
        when(lifecycle.register(context)).thenReturn(future);
        when(lifecycle.claimAdmissionHandle("900", future)).thenReturn(mock(AdmissionHandle.class));
        when(router.select(context, null))
                .thenReturn(
                        PlacementResult.rejected(
                                Response.buildErrorResponse(
                                        StrategyErrorType.NO_PREFILL_WORKER, null)));

        RequestScheduler scheduler =
                new RequestScheduler(
                        configService,
                        router,
                        endpointRegistry,
                        mock(BatchSchedulerReporter.class),
                        mock(EvictionManager.class),
                        lifecycle,
                        new PlacementAvailability());
        scheduler.submit(context);

        verify(router, timeout(1_000)).select(context, null);
        scheduler.closePlacement();
    }

    @Test
    void singleDecisionDoesNotSerializeTheGlobalPlanningFrontier() throws Exception {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        SchedulingTestConfig.useFifoQueue(config);
        SchedulingTestConfig.useSingleDecision(config);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        EndpointRegistry endpointRegistry = mock(EndpointRegistry.class);
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        BatchSchedulerReporter reporter = mock(BatchSchedulerReporter.class);
        PlacementAvailability availability = new PlacementAvailability();

        BalanceContext gate = context(config, 900L);
        CompletableFuture<Response> gateFuture = new CompletableFuture<>();
        CountDownLatch gatePlanningStarted = new CountDownLatch(1);
        CountDownLatch releaseGatePlanning = new CountDownLatch(1);
        when(lifecycle.register(gate)).thenReturn(gateFuture);
        when(lifecycle.claimAdmissionHandle("900", gateFuture))
                .thenReturn(mock(AdmissionHandle.class));
        when(router.select(gate, null))
                .thenAnswer(
                        invocation -> {
                            gatePlanningStarted.countDown();
                            releaseGatePlanning.await(5, TimeUnit.SECONDS);
                            return PlacementResult.rejected(
                                    Response.buildErrorResponse(
                                            StrategyErrorType.NO_PREFILL_WORKER, null));
                        });

        CountDownLatch aggregatePlansStarted = new CountDownLatch(6);
        List<BalanceContext> contexts = new ArrayList<>();
        for (long requestId = 901L; requestId < 907L; requestId++) {
            BalanceContext context = context(config, requestId);
            CompletableFuture<Response> future = new CompletableFuture<>();
            RouteAdmission route = mock(RouteAdmission.class);
            when(lifecycle.register(context)).thenReturn(future);
            when(lifecycle.claimAdmissionHandle(Long.toString(requestId), future))
                    .thenReturn(mock(AdmissionHandle.class));
            when(router.select(context, null))
                    .thenAnswer(
                            invocation -> {
                                aggregatePlansStarted.countDown();
                                return PlacementResult.success(route);
                            });
            ScheduledRequest published = mock(ScheduledRequest.class);
            when(published.prefillEp()).thenReturn(mock(PrefillEndpoint.class));
            when(route.tryEnqueue(context, future, lifecycle))
                    .thenReturn(PlacementResult.success(published));
            contexts.add(context);
        }

        RequestScheduler scheduler =
                new RequestScheduler(
                        configService,
                        router,
                        endpointRegistry,
                        reporter,
                        mock(EvictionManager.class),
                        lifecycle,
                        availability);
        try {
            scheduler.submit(gate);
            assertTrue(gatePlanningStarted.await(5, TimeUnit.SECONDS));
            for (BalanceContext context : contexts) {
                scheduler.submit(context);
            }
            releaseGatePlanning.countDown();
            assertTrue(
                    aggregatePlansStarted.await(5, TimeUnit.SECONDS),
                    "all aggregate slots must be submitted from one captured frontier");
        } finally {
            releaseGatePlanning.countDown();
            scheduler.closePlacement();
        }
    }

    @Test
    void higherPriorityRequestRunsAheadOfBlockedLowerPriorityFrontier() {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        SchedulingTestConfig.usePriorityQueue(config);
        SchedulingTestConfig.useSingleDecision(config);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        EvictionManager evictionManager = mock(EvictionManager.class);

        BalanceContext lowPriority = context(config, 910L, 10);
        BalanceContext highPriority = context(config, 911L, 90);
        CompletableFuture<Response> lowFuture = new CompletableFuture<>();
        CompletableFuture<Response> highFuture = new CompletableFuture<>();
        when(lifecycle.register(lowPriority)).thenReturn(lowFuture);
        when(lifecycle.register(highPriority)).thenReturn(highFuture);
        when(lifecycle.claimAdmissionHandle("910", lowFuture))
                .thenReturn(mock(AdmissionHandle.class));
        when(lifecycle.claimAdmissionHandle("911", highFuture))
                .thenReturn(mock(AdmissionHandle.class));
        when(router.select(lowPriority, null))
                .thenReturn(PlacementResult.blocked(PlacementKey.anyGroup(RoleType.PREFILL)));
        when(router.select(highPriority, null))
                .thenReturn(
                        PlacementResult.rejected(
                                Response.buildErrorResponse(
                                        StrategyErrorType.NO_PREFILL_WORKER, null)));

        RequestScheduler scheduler =
                new RequestScheduler(
                        configService,
                        router,
                        mock(EndpointRegistry.class),
                        mock(BatchSchedulerReporter.class),
                        evictionManager,
                        lifecycle,
                        new PlacementAvailability());
        try {
            scheduler.submit(lowPriority);
            verify(router, timeout(1_000)).select(lowPriority, null);

            scheduler.submit(highPriority);
            verify(router, timeout(1_000)).select(highPriority, null);
            assertFalse(lowFuture.isDone());
        } finally {
            scheduler.closePlacement();
        }
    }

    @Test
    void expiredHeadDoesNotConsumeTheCapacityOpportunity() {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        SchedulingTestConfig.useFifoQueue(config);
        // This contract isolates the ordered-head retry semantics, so it asks
        // for a one-request planning frontier explicitly. A wider frontier may
        // speculatively prepare a bounded suffix, which is covered by the
        // planning-frontier tests instead.
        SchedulingTestConfig.useFixedWindowDecision(config).setMaxRequests(1);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        PlacementAvailability availability = new PlacementAvailability();
        PlacementKey blocker = PlacementKey.anyGroup(RoleType.PREFILL);

        BalanceContext expired = context(config, 801L);
        BalanceContext follower = context(config, 802L);
        CompletableFuture<Response> expiredFuture = new CompletableFuture<>();
        CompletableFuture<Response> followerFuture = new CompletableFuture<>();
        when(lifecycle.register(expired)).thenReturn(expiredFuture);
        when(lifecycle.register(follower)).thenReturn(followerFuture);
        when(lifecycle.claimAdmissionHandle("801", expiredFuture))
                .thenReturn(mock(AdmissionHandle.class));
        when(lifecycle.claimAdmissionHandle("802", followerFuture))
                .thenReturn(mock(AdmissionHandle.class));
        when(router.select(any())).thenReturn(PlacementResult.blocked(blocker));

        RequestScheduler scheduler =
                new RequestScheduler(
                        configService,
                        router,
                        mock(EndpointRegistry.class),
                        mock(BatchSchedulerReporter.class),
                        mock(EvictionManager.class),
                        lifecycle,
                        availability);
        scheduler.submit(expired);
        scheduler.submit(follower);

        // Let the ordered head establish its blocked state before publishing
        // the capacity edge. This mirrors the immutable deadline metadata
        // used by production ingress and removes a test-only race between
        // enqueue and the decision thread.
        verify(router, timeout(1_000)).select(expired, null);
        expired.setSchedulingMetadata(
                SchedulingMetadata.explicit(50, System.currentTimeMillis() - 1L));
        availability.capacityChanged(blocker);

        // The global queue makes one ordered decision at a time.  The
        // follower is not speculatively routed behind a blocked head; once
        // the expired head is removed it receives its single fresh attempt.
        verify(router, timeout(1_000).times(1)).select(follower, null);
        verify(router, times(1)).select(expired, null);
        scheduler.closePlacement();
    }

    @Test
    void endpointConflictAllowsIndependentSuffixCommit() throws Exception {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        SchedulingTestConfig.useFifoQueue(config);
        SchedulingTestConfig.useFixedWindowDecision(config).setMaxRequests(2);
        config.queueScheduler().getDecision().setMaxCollectionWaitMs(0L);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        PlacementAvailability availability = new PlacementAvailability();

        BalanceContext blocked = context(config, 803L);
        BalanceContext independent = context(config, 804L);
        CompletableFuture<Response> blockedFuture = new CompletableFuture<>();
        CompletableFuture<Response> independentFuture = new CompletableFuture<>();
        when(lifecycle.register(blocked)).thenReturn(blockedFuture);
        when(lifecycle.register(independent)).thenReturn(independentFuture);
        when(lifecycle.claimAdmissionHandle("803", blockedFuture))
                .thenReturn(mock(AdmissionHandle.class));
        when(lifecycle.claimAdmissionHandle("804", independentFuture))
                .thenReturn(mock(AdmissionHandle.class));

        PrefillEndpoint fullEndpoint = mockPrefillEndpoint("full-prefill", 8080);
        PrefillEndpoint availableEndpoint = mock(PrefillEndpoint.class);
        RouteAdmission blockedRoute = mock(RouteAdmission.class);
        RouteAdmission independentRoute = mock(RouteAdmission.class);
        ScheduledRequest independentItem = mock(ScheduledRequest.class);
        PlacementKey exactBlocker = PlacementKey.exact(RoleType.PREFILL, "g1", "full-prefill:8080");
        CountDownLatch blockedRouteAttempts = new CountDownLatch(2);
        when(independentItem.prefillEp()).thenReturn(availableEndpoint);
        when(router.select(blocked, null))
                .thenAnswer(
                        invocation -> {
                            blockedRouteAttempts.countDown();
                            return PlacementResult.success(blockedRoute);
                        });
        when(router.select(independent, null))
                .thenReturn(PlacementResult.success(independentRoute));
        when(blockedRoute.tryEnqueue(blocked, blockedFuture, lifecycle))
                .thenReturn(PlacementResult.blocked(exactBlocker));
        when(blockedRoute.blockedEndpoint()).thenReturn(fullEndpoint);
        when(independentRoute.prefillEndpoint()).thenReturn(availableEndpoint);
        when(independentRoute.tryEnqueue(independent, independentFuture, lifecycle))
                .thenReturn(PlacementResult.success(independentItem));

        RequestScheduler scheduler =
                new RequestScheduler(
                        configService,
                        router,
                        mock(EndpointRegistry.class),
                        mock(BatchSchedulerReporter.class),
                        mock(EvictionManager.class),
                        lifecycle,
                        availability);
        try {
            scheduler.submit(blocked);
            scheduler.submit(independent);

            verify(blockedRoute, timeout(1_000).times(1))
                    .tryEnqueue(blocked, blockedFuture, lifecycle);
            verify(independentRoute, timeout(1_000))
                    .tryEnqueue(independent, independentFuture, lifecycle);
            assertFalse(blockedFuture.isDone());

            availability.capacityChanged(new PlacementKey(RoleType.PREFILL, "g1"));
            assertFalse(
                    blockedRouteAttempts.await(100, TimeUnit.MILLISECONDS),
                    "a group-wide edge must not release an exact endpoint blocker");
            availability.capacityChanged(exactBlocker);
            assertTrue(blockedRouteAttempts.await(1, TimeUnit.SECONDS));
        } finally {
            scheduler.closePlacement();
        }
    }

    @Test
    void capacityEventRetriesWaitersInOrderAndIngressDoesNotRetryFailures() throws Exception {
        try (CapacityFixture fixture = new CapacityFixture(0, false)) {
            fixture.submitBlockedRequests();
            assertEquals(List.of(), fixture.admitted);
            for (CapacityRequest request : fixture.requests) {
                assertEquals(
                        1,
                        request.attempts.get(),
                        "every request receives its own placement attempt");
            }
            fixture.releaseSlots(1);
            fixture.requests.get(0).future.get(5, TimeUnit.SECONDS);
            fixture.awaitIndependentCommit();
            assertEquals(List.of("820"), fixture.admitted);
            assertEquals(0, fixture.availableSlots.get());
            assertEquals(2, fixture.requests.get(0).attempts.get());
            assertEquals(2, fixture.requests.get(1).attempts.get());
            assertEquals(
                    1,
                    fixture.requests.get(2).attempts.get(),
                    "a confirming failure stops this capacity round");
            fixture.awaitIndependentCommit();
            assertEquals(
                    2,
                    fixture.requests.get(1).attempts.get(),
                    "unrelated ingress cannot retry failures");
            assertEquals(1, fixture.requests.get(2).attempts.get());
            fixture.releaseSlots(2);
            fixture.awaitAllPublished();
            assertEquals(List.of("820", "821", "822"), fixture.admitted);
            assertEquals(0, fixture.availableSlots.get());
        }
    }

    @Test
    void oneCapacityEventAdmitsAllReleasedSlotsInFifoOrder() throws Exception {
        assertReleasedCapacityAdmitsWaiters(3, 0);
    }

    @Test
    void capacityReleasedDuringPublicationAdmitsWaitersWithoutAnotherEvent() throws Exception {
        assertReleasedCapacityAdmitsWaiters(1, 2);
    }

    @Test
    void capacityReleasedBeforeBlockedReturnRetriesActiveRequestWithoutLosingWakeup()
            throws Exception {
        try (CapacityFixture fixture = new CapacityFixture(0, false)) {
            fixture.submitBlockedRequests();
            CapacityRequest head = fixture.requests.get(0);
            head.beforeBlockedReturn = () -> fixture.releaseSlots(1);

            // Activate the head while the endpoint is still full. Its failed
            // admission publishes a release after reading capacity but before park.
            fixture.availability.capacityChanged(fixture.key);
            head.future.get(5, TimeUnit.SECONDS);
            assertTrue(fixture.requests.get(1).blockedAttempt.await(5, TimeUnit.SECONDS));
            fixture.awaitIndependentCommit();

            assertEquals(List.of("820"), fixture.admitted);
            assertEquals(0, fixture.availableSlots.get());
            assertEquals(
                    3,
                    head.attempts.get(),
                    "the stale full observation must trigger a fresh successful admission");
            assertEquals(2, fixture.requests.get(1).attempts.get());
            assertEquals(1, fixture.requests.get(2).attempts.get());
            fixture.awaitIndependentCommit();
            assertEquals(
                    2,
                    fixture.requests.get(1).attempts.get(),
                    "each failed request waits for another capacity edge");
        }
    }

    @Test
    void capacityWakeLetsEveryReadyRequestChooseAnotherWorker() throws Exception {
        try (CapacityFixture fixture =
                new CapacityFixture(0, false, new CompletableFuture<>(), 1)) {
            fixture.submitBlockedRequests();
            PrefillEndpoint other = mockPrefillEndpoint("other-prefill", 8080);
            for (CapacityRequest request : fixture.requests) {
                RouteAdmission route = mock(RouteAdmission.class);
                ScheduledRequest item = mock(ScheduledRequest.class);
                when(item.prefillEp()).thenReturn(other);
                ServerStatus status = new ServerStatus();
                status.setRole(RoleType.PREFILL);
                when(item.prefill()).thenReturn(status);
                when(route.tryEnqueue(request.context, request.future, fixture.lifecycle))
                        .thenAnswer(
                                i -> {
                                    fixture.admitted.add(request.context.getRequestId());
                                    fixture.pendingReports.add(request);
                                    return PlacementResult.success(item);
                                });
                when(fixture.router.select(request.context, null))
                        .thenReturn(PlacementResult.success(route));
            }
            fixture.availability.capacityChanged(fixture.key);
            fixture.awaitAllPublished();
            assertEquals(List.of("820", "821", "822"), fixture.admitted);
            assertEquals(0, fixture.availableSlots.get(), "the original worker stayed full");
            for (CapacityRequest request : fixture.requests) {
                assertEquals(1, request.attempts.get(), "no retry returned to the full worker");
            }
        }
    }

    @Test
    void cancellingActiveRetryHandsUnusedCapacityToNextWaiter() throws Exception {
        try (CapacityFixture fixture = new CapacityFixture(0, true)) {
            fixture.submitBlockedRequests();
            fixture.releaseSlots(1);
            assertTrue(fixture.headRetryStarted.await(5, TimeUnit.SECONDS));

            assertTrue(fixture.requests.get(0).future.cancel(false));
            fixture.allowHeadRetry.countDown();
            fixture.requests.get(1).future.get(5, TimeUnit.SECONDS);
            assertTrue(fixture.requests.get(2).blockedAttempt.await(5, TimeUnit.SECONDS));
            fixture.awaitIndependentCommit();

            assertEquals(List.of("821"), fixture.admitted);
            assertEquals(0, fixture.availableSlots.get());
            assertEquals(
                    1,
                    fixture.requests.get(0).attempts.get(),
                    "the cancelled active request must not consume the released slot");
            assertEquals(2, fixture.requests.get(2).attempts.get());
        }
    }

    @Test
    void completedActiveRetryHandsOffWithoutItsDelayedCompletionCallback() throws Exception {
        ConcurrentLinkedQueue<Runnable> callbacks = new ConcurrentLinkedQueue<>();
        CompletableFuture<Response> headFuture =
                new CompletableFuture<>() {
                    @Override
                    public CompletableFuture<Response> whenComplete(
                            BiConsumer<? super Response, ? super Throwable> action) {
                        return super.whenCompleteAsync(action, callbacks::add);
                    }
                };
        try (CapacityFixture fixture = new CapacityFixture(0, false, headFuture, 1)) {
            fixture.submitBlockedRequests();
            PrefillEndpoint independent = mockPrefillEndpoint("independent", 8080);
            CapacityRequest first = fixture.createRequest(840L, independent);
            CountDownLatch publicationStarted = new CountDownLatch(1);
            CountDownLatch allowPublication = new CountDownLatch(1);
            first.beforePublication =
                    () -> {
                        publicationStarted.countDown();
                        assertTrue(allowPublication.await(5, TimeUnit.SECONDS));
                        return null;
                    };
            try {
                fixture.scheduler.submit(first.context);
                assertTrue(publicationStarted.await(5, TimeUnit.SECONDS));
                fixture.releaseSlots(1);
                assertTrue(headFuture.complete(new Response()));
                assertEquals(
                        1,
                        callbacks.size(),
                        "the completed active request's cleanup must still be deferred");

                CapacityRequest second = fixture.createRequest(841L, independent);
                fixture.scheduler.submit(second.context);
                allowPublication.countDown();
                second.future.get(5, TimeUnit.SECONDS);
                // Ready waiters progress without another event or completion callback.
                fixture.requests.get(1).future.get(5, TimeUnit.SECONDS);
                assertEquals(
                        1,
                        callbacks.size(),
                        "handoff must not rely on running completion callbacks");
                Runnable callback;
                while ((callback = callbacks.poll()) != null) {
                    callback.run();
                }

                // Even a subsequent edge must not be swallowed by an active request
                // that was removed from the ordered queue during pruning.
                fixture.availability.capacityChanged(fixture.key);
                fixture.requests.get(1).future.get(5, TimeUnit.SECONDS);
                assertEquals(List.of("821"), fixture.admitted);
                assertEquals(0, fixture.availableSlots.get());
                assertEquals(1, fixture.requests.get(0).attempts.get());
            } finally {
                allowPublication.countDown();
            }
        }
    }

    @Test
    void staleEndpointConflictReplansWithoutFixedRetryBudget() {
        FlexlbConfig config = SchedulingTestConfig.batchConfig();
        SchedulingTestConfig.useFifoQueue(config);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        DefaultRouter router = mockRouter();
        RequestRegistry lifecycle = mock(RequestRegistry.class);
        PlacementAvailability availability = new PlacementAvailability();

        BalanceContext context = context(config, 807L);
        CompletableFuture<Response> future = new CompletableFuture<>();
        when(lifecycle.register(context)).thenReturn(future);
        when(lifecycle.claimAdmissionHandle("807", future))
                .thenReturn(mock(AdmissionHandle.class), mock(AdmissionHandle.class));

        PrefillEndpoint staleEndpoint = mockPrefillEndpoint("stale-prefill", 8080);
        RouteAdmission staleRoute = mock(RouteAdmission.class);
        RouteAdmission freshRoute = mock(RouteAdmission.class);
        ScheduledRequest committed = mock(ScheduledRequest.class);
        when(committed.prefillEp()).thenReturn(mock(PrefillEndpoint.class));
        PlacementKey exactBlocker =
                PlacementKey.exact(RoleType.PREFILL, "g1", "stale-prefill:8080");
        when(router.select(context, null))
                .thenReturn(
                        PlacementResult.success(staleRoute), PlacementResult.success(freshRoute));
        when(staleRoute.tryEnqueue(context, future, lifecycle))
                .thenReturn(PlacementResult.blocked(exactBlocker));
        when(staleRoute.blockedEndpoint()).thenReturn(staleEndpoint);
        when(staleRoute.blockedEndpointChanged()).thenReturn(true);
        when(freshRoute.tryEnqueue(context, future, lifecycle))
                .thenReturn(PlacementResult.success(committed));

        RequestScheduler scheduler =
                new RequestScheduler(
                        configService,
                        router,
                        mock(EndpointRegistry.class),
                        mock(BatchSchedulerReporter.class),
                        mock(EvictionManager.class),
                        lifecycle,
                        availability);
        try {
            scheduler.submit(context);

            verify(freshRoute, timeout(1_000)).tryEnqueue(context, future, lifecycle);
            verify(router, times(2)).select(context, null);
        } finally {
            scheduler.closePlacement();
        }
    }

    @Test
    void submissionUsesRequestConfigWithoutReloading() throws Exception {
        Fixture fixture = new Fixture(true);
        try {
            when(fixture.configService.loadBalanceConfig())
                    .thenThrow(
                            new IllegalStateException(
                                    "configuration unavailable after initialization"));
            CompletableFuture<Response> future = fixture.scheduler.submit(fixture.context);

            assertSame(fixture.future, future);
            assertEquals(
                    StrategyErrorType.NO_PREFILL_WORKER.getErrorCode(),
                    future.get(5, TimeUnit.SECONDS).getCode());
            verify(fixture.router).select(fixture.context, null);
        } finally {
            doReturn(fixture.config).when(fixture.configService).loadBalanceConfig();
            fixture.scheduler.closePlacement();
        }
    }

    @Test
    void terminalRouteRejectionDoesNotAcquireDecodeAcceptance() {
        Fixture fixture = new Fixture(true);

        Response response = fixture.scheduler.submit(fixture.context).join();

        assertEquals(StrategyErrorType.NO_PREFILL_WORKER.getErrorCode(), response.getCode());
        verify(fixture.router, timeout(1_000)).select(fixture.context, null);
        verify(fixture.lifecycle, never()).commitRoute(any(), any());
        fixture.scheduler.closePlacement();
    }

    @Test
    void prioritySelectorMissWaitsWithoutInventingAnEvictionRoute() {
        Fixture fixture = new Fixture(true);
        when(fixture.router.select(fixture.context, null))
                .thenReturn(PlacementResult.blocked(PlacementKey.anyGroup(RoleType.PREFILL)));
        CompletableFuture<Response> waiting = fixture.scheduler.submit(fixture.context);

        verify(fixture.router, timeout(1_000)).select(fixture.context, null);
        verify(fixture.evictionManager, never()).tryAdmit(any(), any(), any(), any());
        assertFalse(waiting.isDone());
        verify(fixture.lifecycle, never()).commitRoute(any(), any());
        fixture.scheduler.closePlacement();
    }

    @Test
    void fifoTemporaryDecodeMissRemainsQueued() {
        Fixture fixture = new Fixture(false);
        when(fixture.router.select(fixture.context, null))
                .thenReturn(PlacementResult.blocked(PlacementKey.anyGroup(RoleType.DECODE)));
        CompletableFuture<Response> waiting = fixture.scheduler.submit(fixture.context);

        verify(fixture.router, timeout(1_000)).select(fixture.context, null);
        assertFalse(waiting.isDone());
        verify(fixture.evictionManager, never()).tryAdmit(any(), any(), any(), any());
        verify(fixture.lifecycle, never()).commitRoute(any(), any());
        fixture.scheduler.closePlacement();
    }

    @Test
    void initialPlacementFailureCompletesTheRegisteredGeneration() {
        Fixture fixture = new Fixture(false);
        when(fixture.router.select(fixture.context, null))
                .thenThrow(new IllegalStateException("selector failed"));

        CompletableFuture<Response> returned = fixture.scheduler.submit(fixture.context);

        assertEquals(fixture.future, returned);
        assertEquals(StrategyErrorType.DISPATCH_FAILED.getErrorCode(), returned.join().getCode());
        fixture.scheduler.closePlacement();
    }

    private static DefaultRouter mockRouter() {
        DefaultRouter router = mock(DefaultRouter.class);
        return router;
    }

    private void assertReleasedCapacityAdmitsWaiters(
            int initiallyReleasedSlots, int slotsReleasedDuringPublication) throws Exception {
        try (CapacityFixture fixture = new CapacityFixture(slotsReleasedDuringPublication, false)) {
            fixture.submitBlockedRequests();
            fixture.releaseSlots(initiallyReleasedSlots);
            fixture.awaitAllPublished();

            assertEquals(List.of("820", "821", "822"), fixture.admitted);
            assertEquals(0, fixture.availableSlots.get());
        }
    }

    private static PrefillEndpoint mockPrefillEndpoint(String ip, int port) {
        PrefillEndpoint endpoint = mock(PrefillEndpoint.class);
        WorkerStatus status =
                WorkerStatus.createDiscovered(RoleType.PREFILL, "g1", ip, port, port, "test");
        when(endpoint.getStatus()).thenReturn(status);
        when(endpoint.ipPort()).thenReturn(status.getIpPort());
        when(endpoint.getIp()).thenReturn(ip);
        return endpoint;
    }

    private static BalanceContext context(FlexlbConfig config, long requestId) {
        return context(config, requestId, 50);
    }

    private static BalanceContext context(FlexlbConfig config, long requestId, int priority) {
        BalanceContext context = new BalanceContext(config);
        Request request = new Request();
        request.setRequestId(Long.toString(requestId));
        request.setPriority(priority);
        context.setRequest(request);
        context.setSchedulingMetadata(
                SchedulingMetadata.explicit(priority, System.currentTimeMillis() + 60_000L));
        return context;
    }

    /**
     * Real ordered scheduler with an exact endpoint whose free slots are explicitly controlled.
     */
    private static final class CapacityFixture implements AutoCloseable {
        private final ConcurrentMap<String, CapacityRequest> requestsById =
                new ConcurrentHashMap<>();
        private final DefaultRouter router = mockRouter();
        private final RequestRegistry lifecycle = mock(RequestRegistry.class);
        private final PlacementAvailability availability = new PlacementAvailability();
        private final PrefillEndpoint endpoint = mockPrefillEndpoint("capacity-prefill", 8080);
        private final PlacementKey key =
                PlacementKey.exact(RoleType.PREFILL, "g1", "capacity-prefill:8080");
        private final AtomicInteger availableSlots = new AtomicInteger();
        private final List<String> admitted = new CopyOnWriteArrayList<>();
        private final List<CapacityRequest> requests = new ArrayList<>();
        private final ConcurrentLinkedQueue<CapacityRequest> pendingReports =
                new ConcurrentLinkedQueue<>();
        private final CountDownLatch allPublished = new CountDownLatch(3);
        private final CountDownLatch headRetryStarted = new CountDownLatch(1);
        private final CountDownLatch allowHeadRetry = new CountDownLatch(1);

        private final int slotsReleasedDuringPublication;
        private final boolean pauseHeadRetry;

        private final CompletableFuture<Response> headFuture;
        private final RequestScheduler scheduler;
        private final FlexlbConfig config;

        private long nextIndependentId = 830L;

        private CapacityFixture(int slotsReleasedDuringPublication, boolean pauseHeadRetry) {
            this(slotsReleasedDuringPublication, pauseHeadRetry, new CompletableFuture<>(), 0);
        }

        private CapacityFixture(
                int slotsReleasedDuringPublication,
                boolean pauseHeadRetry,
                CompletableFuture<Response> headFuture,
                int plannerThreads) {
            this.slotsReleasedDuringPublication = slotsReleasedDuringPublication;
            this.pauseHeadRetry = pauseHeadRetry;
            this.headFuture = headFuture;
            FlexlbConfig config = SchedulingTestConfig.batchConfig();
            if (plannerThreads > 0) {
                config = spy(config);
                var runtime = spy(config.getInternalRuntime());
                when(runtime.getQueuePlannerThreads()).thenReturn(plannerThreads);
                when(config.getInternalRuntime()).thenReturn(runtime);
            }
            SchedulingTestConfig.useFifoQueue(config);
            SchedulingTestConfig.useSingleDecision(config);
            SchedulingTestConfig.useNonBatchDispatcher(config).setMaxInflightPerPrefillWorker(3);
            ConfigService configService = mock(ConfigService.class);
            when(configService.loadBalanceConfig()).thenReturn(config);

            this.config = config;
            // Configure shared mocks before starting the scheduler. Independent requests
            // may be added concurrently later, through data rather than new stubbings.
            when(lifecycle.register(any(BalanceContext.class)))
                    .thenAnswer(
                            invocation -> {
                                BalanceContext context = invocation.getArgument(0);
                                return requestsById.get(context.getRequestId()).future;
                            });
            when(lifecycle.claimAdmissionHandle(anyString(), any()))
                    .thenReturn(mock(AdmissionHandle.class));
            when(router.select(any(BalanceContext.class), isNull()))
                    .thenAnswer(
                            invocation -> {
                                BalanceContext context = invocation.getArgument(0);
                                CapacityRequest request = requestsById.get(context.getRequestId());
                                if (request.plans.incrementAndGet() == 2
                                        && context.getRequestId().equals("820")
                                        && pauseHeadRetry) {
                                    headRetryStarted.countDown();
                                    assertTrue(
                                            allowHeadRetry.await(5, TimeUnit.SECONDS),
                                            "the cancelled active request's planning gate must be released");
                                }
                                return PlacementResult.success(request.route);
                            });
            BatchSchedulerReporter reporter = mock(BatchSchedulerReporter.class);
            doAnswer(
                            invocation -> {
                                CapacityRequest request = pendingReports.remove();
                                // The coordinator reports only after retiring the queue entry.
                                // Completing
                                // here cannot hide a lost handoff with an earlier completion
                                // callback.
                                request.future.complete(new Response());
                                if (request.primaryEndpoint) {
                                    allPublished.countDown();
                                }
                                return null;
                            })
                    .when(reporter)
                    .reportRouteSubmitTimeMs(any(), any(), anyLong());
            for (long requestId = 820L; requestId < 823L; requestId++) {
                requests.add(createRequest(requestId, endpoint));
            }
            scheduler =
                    new RequestScheduler(
                            configService,
                            router,
                            mock(EndpointRegistry.class),
                            reporter,
                            mock(EvictionManager.class),
                            lifecycle,
                            availability);
        }

        @Override
        public void close() {
            allowHeadRetry.countDown();
            scheduler.closePlacement();
        }

        private void submitBlockedRequests() throws InterruptedException {
            for (CapacityRequest request : requests) {
                scheduler.submit(request.context);
            }
            RequestLifecycleTestSupport.awaitGlobalCapacityWaiters(scheduler, requests.size());
        }

        private void awaitAllPublished() throws InterruptedException {
            assertTrue(
                    allPublished.await(5, TimeUnit.SECONDS),
                    () ->
                            "released slots must be consumed without another event; admitted="
                                    + admitted
                                    + ", freeSlots="
                                    + availableSlots.get());
        }

        private void awaitIndependentCommit() throws Exception {
            long requestId = nextIndependentId++;
            PrefillEndpoint independent = mockPrefillEndpoint("independent-" + requestId, 8080);
            CapacityRequest request = createRequest(requestId, independent);
            scheduler.submit(request.context);
            request.future.get(5, TimeUnit.SECONDS);
        }

        private CapacityRequest createRequest(long requestId, PrefillEndpoint target) {
            CapacityRequest request =
                    new CapacityRequest(
                            config,
                            requestId,
                            target == endpoint,
                            requestId == 820L ? headFuture : new CompletableFuture<>());
            RouteAdmission route = request.route;
            ScheduledRequest item = mock(ScheduledRequest.class);
            ServerStatus prefill = mock(ServerStatus.class);
            when(prefill.getRole()).thenReturn(RoleType.PREFILL);
            when(item.prefill()).thenReturn(prefill);
            when(item.prefillEp()).thenReturn(target);
            when(route.prefillEndpoint()).thenReturn(target);
            when(route.blockedEndpoint()).thenReturn(target);
            when(route.tryEnqueue(request.context, request.future, lifecycle))
                    .thenAnswer(
                            invocation -> {
                                request.attempts.incrementAndGet();
                                request.beforePublication.call();
                                if (request.primaryEndpoint) {
                                    int slots =
                                            availableSlots.getAndUpdate(
                                                    value -> value > 0 ? value - 1 : value);
                                    if (slots == 0) {
                                        request.blockedAttempt.countDown();
                                        Runnable hook = request.beforeBlockedReturn;
                                        request.beforeBlockedReturn = null;
                                        if (hook != null) {
                                            hook.run();
                                        }
                                        return PlacementResult.blocked(key);
                                    }
                                    admitted.add(Long.toString(requestId));
                                    if (requestId == 820L && slotsReleasedDuringPublication > 0) {
                                        // Status reconciliation releases capacity before
                                        // publication returns
                                        // and before the global queue can retire this active
                                        // request.
                                        releaseSlots(slotsReleasedDuringPublication);
                                    }
                                }
                                pendingReports.add(request);
                                return PlacementResult.success(item);
                            });
            requestsById.put(Long.toString(requestId), request);
            return request;
        }

        private void releaseSlots(int count) {
            availableSlots.addAndGet(count);
            availability.capacityChanged(key);
        }
    }

    /**
     * Constructs a request with controlled capacity requirements for scheduler tests.
     */
    private static final class CapacityRequest {
        private final AtomicInteger plans = new AtomicInteger();
        private final BalanceContext context;
        private final CompletableFuture<Response> future;
        private final AtomicInteger attempts = new AtomicInteger();
        private final RouteAdmission route = mock(RouteAdmission.class);
        private final CountDownLatch blockedAttempt = new CountDownLatch(1);
        private final boolean primaryEndpoint;
        private Callable<Void> beforePublication = () -> null;
        private Runnable beforeBlockedReturn;

        private CapacityRequest(
                FlexlbConfig config,
                long requestId,
                boolean primaryEndpoint,
                CompletableFuture<Response> future) {
            context = context(config, requestId);
            this.primaryEndpoint = primaryEndpoint;
            this.future = future;
        }
    }

    /**
     * Provides scheduler dependencies for request-capacity scenarios.
     */
    private static final class Fixture {
        private final long requestId = 701L;
        private final FlexlbConfig config = SchedulingTestConfig.batchConfig();
        private final ConfigService configService = mock(ConfigService.class);
        private final DefaultRouter router = mockRouter();
        private final EvictionManager evictionManager = mock(EvictionManager.class);
        private final RequestRegistry lifecycle = mock(RequestRegistry.class);
        private final PlacementAvailability availability = new PlacementAvailability();
        private final BalanceContext context = mock(BalanceContext.class);
        private final CompletableFuture<Response> future = new CompletableFuture<>();
        private final RequestScheduler scheduler;

        private Fixture(boolean priority) {
            if (priority) {
                SchedulingTestConfig.usePriorityQueue(config);
            } else {
                SchedulingTestConfig.useFifoQueue(config);
            }
            when(configService.loadBalanceConfig()).thenReturn(config);
            when(context.getRequest()).thenReturn(new Request());
            when(context.getConfig()).thenReturn(config);
            when(context.getRequestId()).thenReturn(Long.toString(requestId));
            when(lifecycle.register(context)).thenReturn(future);
            when(lifecycle.claimAdmissionHandle(Long.toString(requestId), future))
                    .thenReturn(mock(AdmissionHandle.class));
            when(lifecycle.publishDecisionResponseAsync(anyString(), any(), any()))
                    .thenAnswer(
                            invocation -> {
                                @SuppressWarnings("unchecked")
                                CompletableFuture<Response> responseFuture =
                                        (CompletableFuture<Response>) invocation.getArgument(1);
                                responseFuture.complete(invocation.getArgument(2));
                                return true;
                            });
            when(router.select(context, null))
                    .thenReturn(
                            PlacementResult.rejected(
                                    Response.buildErrorResponse(
                                            StrategyErrorType.NO_PREFILL_WORKER, null)));
            scheduler =
                    new RequestScheduler(
                            configService,
                            router,
                            mock(EndpointRegistry.class),
                            mock(BatchSchedulerReporter.class),
                            evictionManager,
                            lifecycle,
                            availability);
        }
    }
}
