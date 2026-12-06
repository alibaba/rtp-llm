package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.queue.OrderedRequestQueue;
import org.flexlb.balance.queue.SchedulingQueue;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.schedule.RequestContext.SelectionAttempt;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.worker.endpoint.CapacityKey;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.springframework.test.util.ReflectionTestUtils;

import java.time.Duration;
import java.util.Map;
import java.util.WeakHashMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.LockSupport;
import java.util.concurrent.locks.StampedLock;
import java.util.function.Supplier;

import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.when;

/**
 * Builds real request owners and shared facilities; contains no request state machine.
 */
public final class SchedulerTestSupport {
    private static final Map<RequestLifecycle, RequestRepository> mockRepositories =
            new WeakHashMap<>();
    private static final Map<RequestRepository, Boolean> knownRepositories = new WeakHashMap<>();
    private static final Map<PrefillEndpoint, RequestRepository> endpointRepositories =
            java.util.Collections.synchronizedMap(new WeakHashMap<>());
    private static final Map<RequestContext, RequestLifecycle> testOwners =
            java.util.Collections.synchronizedMap(new WeakHashMap<>());
    private static final Map<RequestRoute, RequestContext> testRouteContexts =
            java.util.Collections.synchronizedMap(new WeakHashMap<>());

    public static RequestScheduler createStartedScheduler(
            RequestLifecycle lifecycle,
            FlexlbConfig config,
            RequestRouteSelector router,
            RequestPreemption preemption,
            CapacityNotifier availability,
            SchedulingQueue queue) {
        var scheduler =
                SchedulerTestServices.create(
                        lifecycle, config, router, preemption, availability, queue);
        scheduler.start();
        return scheduler;
    }

    public static DecodeEndpoint mockDecodeEndpoint() {
        return RequestProtocolTestSupport.decodeEndpoint();
    }

    public static void associateEndpoint(PrefillEndpoint endpoint, RequestRepository repository) {
        endpointRepositories.put(endpoint, repository);
    }

    public static void bindEndpointOwner(PrefillEndpoint endpoint, RequestRoute route) {
        var context = contextOf(route);
        if (context == null) {
            context = mock(RequestContext.class);
            associateRoute(route, context);
            var repository = endpointRepositories.get(endpoint);
            var active = repository == null ? null : repository.findActive(route.requestId());
            var owner = active == null ? null : repository.ownerOf(active);
            bindOwner(context, owner == null ? mock(RequestLifecycle.class) : owner);
        } else if (ownerOf(context) == null) {
            var repository = endpointRepositories.get(endpoint);
            var active = repository == null ? null : repository.findActive(route.requestId());
            var owner = active == null ? null : repository.ownerOf(active);
            bindOwner(context, owner == null ? mock(RequestLifecycle.class) : owner);
        }
        var owner = ownerOf(context);
        if (repository(owner) == null || !context.isRegistered()) {
            if (org.mockito.Mockito.mockingDetails(context).isMock()) {
                when(context.committedRoute()).thenReturn(route);
                when(context.getConfig()).thenReturn(SchedulingTestConfig.newConfig());
            } else {
                long now = System.currentTimeMillis();
                RequestProtocolTestSupport.register(
                        context,
                        route.requestId(),
                        now,
                        context.getRequestExpiresAtMs(),
                        context.getConfig().getRequestLifecycle().getInactivityTimeoutMs(),
                        StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
                var placement = context.beginRouteSelection();
                if (placement != null) {
                    context.tryCommitRoute(
                            placement,
                            route,
                            now,
                            0L,
                            StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
                }
            }
        }
    }

    public static RequestContext contextOf(RequestRoute route) {
        return route == null ? null : testRouteContexts.get(route);
    }

    public static void associateRoute(RequestRoute route, RequestContext context) {
        if (route != null && context != null) testRouteContexts.put(route, context);
    }

    public static void bindOwner(RequestContext context, RequestLifecycle owner) {
        if (context != null && owner != null) {
            testOwners.put(context, owner);
        }
    }

    public static RequestLifecycle ownerOf(RequestContext context) {
        if (context == null) return null;
        synchronized (knownRepositories) {
            for (var repo : knownRepositories.keySet()) {
                var found = repo.ownerOf(context);
                if (found != null) return found;
            }
        }
        var owner = testOwners.get(context);
        if (owner != null) return owner;
        synchronized (mockRepositories) {
            for (var entry : mockRepositories.entrySet()) {
                var found = entry.getValue().ownerOf(context);
                if (found != null) return found;
            }
        }
        return null;
    }

    public static synchronized RequestRepository repository(RequestLifecycle owner) {
        if (owner == null) return null;
        var repo = (RequestRepository) ReflectionTestUtils.getField(owner, "repository");
        if (repo != null) {
            synchronized (knownRepositories) {
                knownRepositories.put(repo, Boolean.TRUE);
            }
            return repo;
        }
        return mockRepositories.computeIfAbsent(owner, SchedulerTestSupport::mockRepository);
    }

    public static synchronized RequestRepository repository(RequestScheduler owner) {
        return repository(lifecycle(owner));
    }

    public static RequestLifecycle lifecycle(RequestScheduler scheduler) {
        return SchedulerTestServices.lifecycle(scheduler);
    }

    public static RequestLifecycle lifecycle(RequestLifecycle lifecycle) {
        return lifecycle;
    }

    public static void stubOwner(
            RequestRepository repository, RequestContext context, RequestLifecycle owner) {
        when(repository.ownerOf(context)).thenReturn(owner);
        when(repository.isOwnedBy(context, owner)).thenReturn(true);
    }

    public static void awaitRequestWork(SchedulerTestServices runtime) {
        var tracker = runtime.executionTracker();
        if (isThreadFlagActive(tracker, "executingWork")) {
            var lock = (StampedLock) ReflectionTestUtils.getField(tracker, "workLock");
            long until = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
            while (System.nanoTime() < until) {
                if (lock.getReadLockCount() == 1) return;
                LockSupport.parkNanos(1_000_000L);
            }
            throw new AssertionError("other request work did not drain while running a race hook");
        }
        var sched = runtime.registeredScheduler();
        if (sched instanceof DirectRequestScheduler direct
                && !isThreadFlagActive(direct, "selecting")) {
            org.junit.jupiter.api.Assertions.assertTrue(
                    direct.awaitStopped(System.nanoTime() + TimeUnit.SECONDS.toNanos(5)));
        }
        tracker.awaitWork();
    }

    public static ScheduledThreadPoolExecutor cleanupExecutor(SchedulerTestServices runtime) {
        return (ScheduledThreadPoolExecutor)
                ReflectionTestUtils.getField(runtime, "cleanupTimerExecutor");
    }

    public static DefaultRequestPreemption routePreemption(RequestLifecycle owner) {
        var config = mock(ConfigService.class);
        when(config.loadBalanceConfig()).thenReturn(SchedulingTestConfig.newConfig());
        return new DefaultRequestPreemption(
                repository(owner),
                mock(RequestSchedulerReporter.class),
                config,
                new DecodePreemptionPlanner());
    }

    public static SchedulerTestServices runtime(Object owner) {
        return SchedulerTestServices.forOwner(owner);
    }

    public static DefaultRequestPreemption routePreemption(RequestScheduler owner) {
        return routePreemption(lifecycle(owner));
    }

    public static EngineRequestCanceller dispatcher() {
        return spy(new EngineRequestCanceller(mock(EngineGrpcClient.class)));
    }

    public static EngineRequestCanceller dispatcher(SchedulerTestServices runtime) {
        return runtime.dispatcher;
    }

    public static RequestLifecycle create(
            ConfigService config,
            DeliveryMetricsReporter batches,
            RequestSchedulerReporter requests,
            TheoryCacheHitReporter trace) {
        return createLifecycle(
                config,
                batches,
                requests,
                trace,
                mock(RequestRouteSelector.class),
                RequestPreemptionTestSupport.mock(),
                new CapacityNotifier(),
                false);
    }

    public static RequestScheduler create(
            ConfigService config,
            DeliveryMetricsReporter batches,
            RequestSchedulerReporter requests,
            TheoryCacheHitReporter trace,
            RequestRouteSelector router,
            RequestPreemption eviction,
            CapacityNotifier availability) {
        var lc =
                createLifecycle(
                        config, batches, requests, trace, router, eviction, availability, true);
        return SchedulerTestServices.scheduler(lc);
    }

    public static RequestScheduler create(
            SchedulerTestServices runtime,
            ConfigService config,
            DeliveryMetricsReporter batches,
            TheoryCacheHitReporter trace,
            RequestRouteSelector router,
            RequestPreemption eviction,
            CapacityNotifier availability) {
        return createScheduler(
                runtime, config, batches, trace, router, eviction, availability, true);
    }

    public static SelectionAttempt claim(
            RequestLifecycle lifecycle, String id, CompletableFuture<?> future) {
        var context = repository(lifecycle).findActive(id);
        return context != null && context.getFuture() == future
                ? lifecycle.tryBeginSelection(context)
                : null;
    }

    public static SelectionAttempt claim(
            RequestScheduler scheduler, String id, CompletableFuture<?> future) {
        return claim(lifecycle(scheduler), id, future);
    }

    static boolean isAdmissionOpen(RequestLifecycle lifecycle, RequestContext context) {
        synchronized (context) {
            return !repository(lifecycle).isClosed()
                    && repository(lifecycle).isOwnedBy(context, lifecycle)
                    && context.isOpenForPlanning();
        }
    }

    static boolean isAdmissionOpen(RequestScheduler scheduler, RequestContext context) {
        return isAdmissionOpen(lifecycle(scheduler), context);
    }

    static SelectionResult<RequestRoute, CapacityKey> selectAndPublish(
            RequestScheduler scheduler,
            RequestContext context,
            Supplier<SelectionResult<RequestRoute, CapacityKey>> selection) {
        if (scheduler instanceof DirectRequestScheduler direct) {
            return direct.selectAndPublish(context, selection);
        }
        return selectAndPublish(lifecycle(scheduler), context, selection);
    }

    static SelectionResult<RequestRoute, CapacityKey> selectAndPublish(
            RequestLifecycle lifecycle,
            RequestContext context,
            Supplier<SelectionResult<RequestRoute, CapacityKey>> selection) {
        if (SchedulerTestServices.scheduler(lifecycle) instanceof DirectRequestScheduler direct) {
            return direct.selectAndPublish(context, selection);
        }
        var attempt = lifecycle.tryBeginSelection(context);
        return attempt == null
                ? SelectionResult.closed()
                : selectAndPublish(lifecycle, attempt, selection);
    }

    static SelectionResult<RequestRoute, CapacityKey> selectAndPublish(
            RequestScheduler scheduler,
            SelectionAttempt routing,
            Supplier<SelectionResult<RequestRoute, CapacityKey>> selection) {
        return selectAndPublish(lifecycle(scheduler), routing, selection);
    }

    static SelectionResult<RequestRoute, CapacityKey> selectAndPublish(
            RequestLifecycle lifecycle,
            SelectionAttempt routing,
            Supplier<SelectionResult<RequestRoute, CapacityKey>> selection) {
        var context = routing.requestContext();
        try {
            var selected = java.util.Objects.requireNonNull(selection.get(), "routing result");
            context.recordRoutingDiagnostics(routing, selected.diagnostics());
            if (selected.status() != SelectionResult.Status.SUCCESS) {
                if (context.isResponseDone() || !context.canPublishRoute(routing)) {
                    return SelectionResult.closed();
                }
                return selected;
            }
            var route = selected.value();
            var commit = lifecycle.commitRoute(routing, route);
            return switch (commit.status()) {
                case COMMITTED -> SelectionResult.success(route);
                case RETRY -> SelectionResult.retry(commit.failure());
                case REJECTED -> SelectionResult.rejected(commit.failure());
                case CLOSED -> SelectionResult.closed();
            };
        } finally {
            lifecycle.endSelection(routing);
        }
    }

    static void startScheduling(RequestScheduler scheduler) {
        scheduler.start();
    }

    static RequestLifecycle spyLifecycle(RequestScheduler scheduler) {
        return lifecycle(scheduler);
    }

    static ShutdownResult shutdown(SchedulerTestServices runtime) {
        return runtime.shutdown(ShutdownMode.IMMEDIATE, Duration.ZERO);
    }

    static RequestScheduler initializedScheduler(SchedulerTestServices runtime) {
        return runtime.registeredScheduler();
    }

    static void closeRequestWork(SchedulerTestServices runtime) {
        awaitRequestWork(runtime);
        runtime.tasks.close();
    }

    static ExpirationTimer timer(SchedulerTestServices runtime) {
        return runtime.deadlines();
    }

    static void closeRequestExecutors(SchedulerTestServices runtime) {
        Throwable failure =
                org.flexlb.util.Failures.run(null, runtime.executionTracker()::awaitWork);
        failure = org.flexlb.util.Failures.run(failure, runtime.dispatcher::awaitStops);
        failure = org.flexlb.util.Failures.run(failure, runtime.tasks::close);
        failure = org.flexlb.util.Failures.run(failure, runtime.responseDispatcher()::close);
        failure = org.flexlb.util.Failures.run(failure, runtime::closeTimers);
        org.flexlb.util.Failures.rethrow(failure, "fixture execution resources failed to close");
    }

    static ResponseDispatcher responseDispatcher(SchedulerTestServices runtime) {
        return runtime.responseDispatcher();
    }

    static Stage stage(RequestContext context) {
        var phase = context.phase();
        if (phase == RequestContext.Phase.CLOSED) return Stage.FINISHED;
        if (phase == RequestContext.Phase.ENDING) return Stage.FINALIZING;
        if (context.committedRoute() != null) return Stage.DELIVERING;
        if (context.currentSelectionAttempt() != null) return Stage.ROUTING;
        return Stage.QUEUED;
    }

    static CancelReason cancellationReason(RequestContext context) {
        return context.cancellationReason();
    }

    static RequestRoute delivery(RequestContext context) {
        return context.committedRoute();
    }

    static boolean isOpen(RequestContext context) {
        return context.isOpenForPlanning() && !context.isResponseDone();
    }

    static EngineGrpcClient engineClient(Object owner) {
        return (EngineGrpcClient)
                DeliveryTestSupport.getField(runtime(owner).dispatcher, "grpcClient");
    }

    static Throwable failure(Object owner) {
        return SchedulerTestServices.failure(runtime(owner));
    }

    static RequestState requestRecordForArchive(RequestLifecycle owner, RequestState state) {
        var archived = repository(owner).findArchived(state.requestId(), RequestPhase.GENERATION);
        return archived == null ? state : archived;
    }

    static RequestState requestRecordForArchive(RequestScheduler owner, RequestState state) {
        return requestRecordForArchive(lifecycle(owner), state);
    }

    static RequestLifecycle createLifecycle(
            ConfigService config,
            DeliveryMetricsReporter batches,
            RequestSchedulerReporter requests,
            TheoryCacheHitReporter trace,
            RequestRouteSelector router,
            RequestPreemption eviction,
            CapacityNotifier availability,
            boolean startPlacement) {
        var runtime =
                spy(
                        new SchedulerTestServices(
                                new RequestRepository(),
                                mock(EndpointRegistry.class),
                                batches,
                                requests,
                                dispatcher(),
                                config,
                                mock(EngineGrpcClient.class)));
        var scheduler =
                createScheduler(
                        runtime,
                        config,
                        batches,
                        trace,
                        router,
                        eviction,
                        availability,
                        startPlacement);
        return lifecycle(scheduler);
    }

    private static RequestScheduler createScheduler(
            SchedulerTestServices runtime,
            ConfigService config,
            DeliveryMetricsReporter batches,
            TheoryCacheHitReporter trace,
            RequestRouteSelector router,
            RequestPreemption eviction,
            CapacityNotifier availability,
            boolean startPlacement) {
        var settings = config.loadBalanceConfig();
        var lifecycle =
                spy(
                        runtime.newLifecycle(
                                settings,
                                org.flexlb.worker.endpoint.DecodeResources.AdmissionCapacity
                                        .fromConfig(settings),
                                trace));
        synchronized (knownRepositories) {
            knownRepositories.put(runtime.requests(), Boolean.TRUE);
        }
        SchedulerTestServices.bind(lifecycle, runtime);
        RequestScheduler scheduler;
        if (settings.isQueue()) {
            scheduler =
                    mock(
                            QueuedRequestScheduler.class,
                            org.mockito.Mockito.withSettings()
                                    .useConstructor(
                                            settings,
                                            lifecycle,
                                            runtime.requests(),
                                            router,
                                            eviction,
                                            availability,
                                            new OrderedRequestQueue(settings.isPriorityOrdering()))
                                    .defaultAnswer(org.mockito.Mockito.CALLS_REAL_METHODS));
        } else {
            scheduler =
                    mock(
                            DirectRequestScheduler.class,
                            org.mockito.Mockito.withSettings()
                                    .useConstructor(router, lifecycle)
                                    .defaultAnswer(org.mockito.Mockito.CALLS_REAL_METHODS));
        }
        SchedulerTestServices.bind(scheduler, lifecycle, runtime);
        runtime.registerScheduler(scheduler);
        if (startPlacement || scheduler instanceof DirectRequestScheduler) scheduler.start();
        return scheduler;
    }

    private static boolean isThreadFlagActive(Object target, String field) {
        @SuppressWarnings("unchecked")
        var flag = (ThreadLocal<Boolean>) ReflectionTestUtils.getField(target, field);
        return flag != null && Boolean.TRUE.equals(flag.get());
    }

    private static RequestRepository mockRepository(RequestLifecycle owner) {
        var repository = mock(RequestRepository.class);
        when(repository.findActive(org.mockito.ArgumentMatchers.anyString()))
                .thenAnswer(
                        call -> {
                            var context = mock(RequestContext.class);
                            bindOwner(context, owner);
                            return context;
                        });
        when(repository.ownerOf(org.mockito.ArgumentMatchers.any()))
                .thenAnswer(call -> ownerOf(call.getArgument(0)));
        when(repository.isOwnedBy(
                        org.mockito.ArgumentMatchers.any(), org.mockito.ArgumentMatchers.any()))
                .thenAnswer(call -> ownerOf(call.getArgument(0)) == call.getArgument(1));
        return repository;
    }

    enum Stage {
        QUEUED,
        ROUTING,
        READY_TO_DELIVER,
        RESULT_PENDING,
        DELIVERING,
        FINALIZING,
        FINISHED
    }
}
