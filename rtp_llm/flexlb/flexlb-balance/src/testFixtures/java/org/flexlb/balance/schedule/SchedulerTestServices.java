package org.flexlb.balance.schedule;

import org.flexlb.balance.metrics.DeliveryMetricsReporter;
import org.flexlb.balance.metrics.RequestSchedulerReporter;
import org.flexlb.balance.queue.SchedulingQueue;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.requestlog.TheoryCacheHitReporter;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.balance.strategy.RoleSelection;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.util.Failures;
import org.flexlb.util.Logger;
import org.flexlb.worker.endpoint.CapacityNotifier;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.DecodeResources;
import org.flexlb.worker.endpoint.EndpointRegistry;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.flexlb.worker.rpc.EngineGrpcClient;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.test.util.ReflectionTestUtils;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.function.BiConsumer;
import java.util.function.Consumer;
import java.util.function.LongSupplier;
import java.util.function.Supplier;

import static com.google.common.base.Preconditions.checkState;

/**
 * Shared test setup and teardown for scheduler protocol tests.
 */
public final class SchedulerTestServices {
    private static final long EXPIRATION_MAINTENANCE_INTERVAL_MS = 60_000L;
    private static final long TERMINAL_RETENTION_MS = 10_000L;

    private static final Map<Object, SchedulerTestServices> owners =
            Collections.synchronizedMap(new WeakHashMap<>());
    private static final Map<RequestScheduler, RequestLifecycle> schedulerLifecycles =
            Collections.synchronizedMap(new WeakHashMap<>());
    private static final Map<RequestLifecycle, RequestScheduler> lifecycleSchedulers =
            Collections.synchronizedMap(new WeakHashMap<>());

    private final RequestRepository requests;
    private final EndpointRegistry endpoints;
    final DeliveryMetricsReporter deliveryReporter;
    final RequestSchedulerReporter requestReporter;
    public final EngineRequestCanceller dispatcher;
    private final LongSupplier clock;
    final EngineGrpcClient engineClient;
    private final ScheduledThreadPoolExecutor cleanupTimerExecutor =
            SchedulerConfiguration.newTimerExecutor(2, "flexlb-request-cleanup-");
    private final TaskTimer taskTimer =
            new SchedulerConfiguration().taskTimer(cleanupTimerExecutor);
    private final ScheduledThreadPoolExecutor deadlineTimerExecutor =
            SchedulerConfiguration.newTimerExecutor(1, "request-scheduler-expiration-");
    private final TaskTimer deadlineTaskTimer =
            new SchedulerConfiguration().deadlineTaskTimer(deadlineTimerExecutor);
    final ExecutorService tasks = Executors.newVirtualThreadPerTaskExecutor();
    private final ResponseDispatcher responseDispatcher;
    private final ExpirationTimer timer;
    private final RouteExecutionTracker executionTracker;
    private final Object schedulerLock = new Object();

    private RequestScheduler scheduler;
    private RequestLifecycle primaryLifecycle;
    private Throwable failure;

    public SchedulerTestServices(
            RequestRepository requests,
            EndpointRegistry endpoints,
            DeliveryMetricsReporter deliveryReporter,
            RequestSchedulerReporter requestReporter,
            EngineRequestCanceller dispatcher,
            ConfigService config,
            EngineGrpcClient engineClient) {
        this(
                requests,
                endpoints,
                deliveryReporter,
                requestReporter,
                dispatcher,
                config,
                engineClient,
                System::currentTimeMillis);
    }

    public SchedulerTestServices(
            RequestRepository requests,
            EndpointRegistry endpoints,
            DeliveryMetricsReporter deliveryReporter,
            RequestSchedulerReporter requestReporter,
            EngineRequestCanceller dispatcher,
            ConfigService config,
            EngineGrpcClient engineClient,
            LongSupplier clock) {
        this(
                requests,
                endpoints,
                deliveryReporter,
                requestReporter,
                dispatcher,
                config,
                engineClient,
                clock,
                true);
    }

    public SchedulerTestServices(
            RequestRepository requests,
            EndpointRegistry endpoints,
            DeliveryMetricsReporter deliveryReporter,
            RequestSchedulerReporter requestReporter,
            EngineRequestCanceller dispatcher,
            ConfigService config,
            EngineGrpcClient engineClient,
            LongSupplier clock,
            boolean spyExecutionTracker) {
        this.engineClient = Objects.requireNonNull(engineClient);
        this.requests = Objects.requireNonNull(requests, "requests");
        this.endpoints = Objects.requireNonNull(endpoints, "endpoints");
        this.deliveryReporter = Objects.requireNonNull(deliveryReporter, "deliveryReporter");
        this.requestReporter = Objects.requireNonNull(requestReporter, "requestReporter");
        this.dispatcher = Objects.requireNonNull(dispatcher, "dispatcher");
        this.clock = Objects.requireNonNull(clock, "clock");
        this.responseDispatcher =
                new ResponseDispatcher(
                        config.loadBalanceConfig()
                                .getInternalRuntime()
                                .getResponseCompletionThreads());
        this.timer = new ExpirationTimer(requests, deadlineTaskTimer);
        var tracker = new RouteExecutionTracker(requests, timer, dispatcher, tasks);
        this.executionTracker =
                spyExecutionTracker
                        ? org.mockito.Mockito.mock(
                                RouteExecutionTracker.class,
                                org.mockito.Mockito.withSettings()
                                        .spiedInstance(tracker)
                                        .defaultAnswer(org.mockito.Mockito.CALLS_REAL_METHODS)
                                        .stubOnly())
                        : tracker;
    }

    public static SelectionResult<RequestRoute, org.flexlb.worker.endpoint.CapacityKey>
            registerSelection(RequestContext context, List<RoleSelection> selections) {
        var registered = new ArrayList<RoleSelection>();
        boolean transferred = false;
        try {
            for (var role : selections) {
                var metadata = role.toServerStatus(context.getRequestId());
                if (role.role().supportsPrefill()) {
                    var endpoint = (PrefillEndpoint) role.endpoint();
                    var registration =
                            endpoint.tryRegisterSelection(
                                    context.getRequestId(),
                                    endpoint.selectionSnapshot(),
                                    role.computeTokens(),
                                    -1L);
                    if (registration.status() == WorkerEndpoint.RegistrationStatus.VERSION_CONFLICT
                            || registration.status()
                                    == WorkerEndpoint.RegistrationStatus.UNAVAILABLE) {
                        return SelectionResult.retry();
                    }
                    if (registration.status() != WorkerEndpoint.RegistrationStatus.REGISTERED) {
                        return SelectionResult.blocked(role.capacityKey());
                    }
                    registered.add(
                            SelectionTestSupport.prefill(
                                    endpoint,
                                    metadata,
                                    role.computeTokens(),
                                    registration.value()));
                } else if (role.role() == RoleType.DECODE) {
                    var endpoint = (DecodeEndpoint) role.endpoint();
                    var request = context.getRequest();
                    var acquired =
                            endpoint.tryRegisterSelection(
                                    context.getRequestId(),
                                    endpoint.selectionSnapshot(),
                                    request.getHardKvTokens(),
                                    request.getExpectedKvTokens(),
                                    context.getPriority());
                    if (acquired.status() == WorkerEndpoint.RegistrationStatus.VERSION_CONFLICT
                            || acquired.status() == WorkerEndpoint.RegistrationStatus.UNAVAILABLE) {
                        return SelectionResult.retry();
                    }
                    if (acquired.status() != WorkerEndpoint.RegistrationStatus.REGISTERED) {
                        return SelectionResult.blocked(role.capacityKey());
                    }
                    registered.add(
                            SelectionTestSupport.decode(endpoint, metadata, acquired.value()));
                } else {
                    registered.add(role);
                }
            }
            var route =
                    new RequestRoute(
                            context.getRequestId(),
                            context.getConfig().getRequestLifecycle(),
                            registered);
            transferred = true;
            return SelectionResult.success(route);
        } finally {
            if (!transferred) {
                Throwable problem = null;
                for (var role : registered) {
                    if (role.registration() != null) {
                        problem =
                                Failures.run(
                                        problem,
                                        () ->
                                                ((org.flexlb.worker.endpoint.SelectionRollback)
                                                                role.endpoint())
                                                        .rollbackSelection(role.registration()));
                    }
                }
                Failures.rethrow(problem, "fixture registration rollback");
            }
        }
    }

    public static CompletableFuture<Response> submit(
            RequestLifecycle lifecycle, RequestScheduler scheduler, RequestContext context) {
        return new SubmissionEntry(lifecycle, scheduler).submit(context);
    }

    public static CompletableFuture<Response> submit(
            RequestLifecycle lifecycle,
            RequestScheduler scheduler,
            RequestContext context,
            Runnable onRegistered) {
        return new SubmissionEntry(lifecycle, scheduler).submit(context, onRegistered);
    }

    public static CompletableFuture<Response> submit(
            RequestLifecycle lifecycle, RequestContext context) {
        return entry(lifecycle).submit(context);
    }

    public static SubmissionEntry entry(RequestScheduler scheduler) {
        return new SubmissionEntry(lifecycle(scheduler), scheduler);
    }

    public static RequestLifecycle lifecycle(RequestScheduler scheduler) {
        if (scheduler == null) return null;
        var found = schedulerLifecycles.get(scheduler);
        if (found != null) return found;
        if (scheduler instanceof DirectRequestScheduler || scheduler instanceof QueuedRequestScheduler) {
            return (RequestLifecycle) ReflectionTestUtils.getField(scheduler, "lifecycle");
        }
        var runtime = forOwner(scheduler);
        return runtime == null ? null : runtime.primaryLifecycle();
    }

    public static SchedulerTestServices forOwner(Object value) {
        if (value == null) return null;
        synchronized (owners) {
            var found = owners.get(value);
            if (found != null) return found;
            if (value instanceof RequestScheduler s) {
                var lc = schedulerLifecycles.get(s);
                if (lc != null) return owners.get(lc);
            }
            if (value instanceof RequestLifecycle lc && scheduler(lc) != null) {
                return owners.get(scheduler(lc));
            }
            return null;
        }
    }

    public static RequestScheduler scheduler(RequestLifecycle owner) {
        return owner == null ? null : lifecycleSchedulers.get(owner);
    }

    public static RequestScheduler scheduler(RequestScheduler scheduler) {
        return scheduler;
    }

    public static SubmissionEntry entry(RequestLifecycle lifecycle) {
        return new SubmissionEntry(lifecycle, scheduler(lifecycle));
    }

    public static RouteExecutionTracker executionTracker(Object owner) {
        var runtime = forOwner(owner);
        if (runtime != null) return runtime.executionTracker();
        if (owner instanceof RequestLifecycle lc) {
            return (RouteExecutionTracker) ReflectionTestUtils.getField(lc, "executionTracker");
        }
        return null;
    }

    public static int pendingDeliveryRequestCount(RequestRepository repository) {
        return repository
                .snapshotActive(
                        request ->
                                request.phase() == RequestContext.Phase.OPEN
                                        && request.committedRoute() == null)
                .size();
    }

    public static void setDependency(SchedulerTestServices fixture, String name, Object value) {
        if ("responseCompletions".equals(name)) name = "responseDispatcher";
        ReflectionTestUtils.setField(fixture, name, value);
        String lcField =
                switch (name) {
                    case "timer" -> "expirationTimer";
                    case "responseDispatcher" -> "responseDispatcher";
                    default -> null;
                };
        String trackerField =
                switch (name) {
                    case "timer" -> "expirationTimer";
                    case "tasks" -> "requestWork";
                    case "dispatcher" -> "engineRequestCanceller";
                    default -> null;
                };
        if (trackerField != null) {
            ReflectionTestUtils.setField(fixture.executionTracker, trackerField, value);
        }
        if (lcField != null) {
            synchronized (owners) {
                for (var entry : owners.entrySet()) {
                    if (entry.getValue() == fixture && entry.getKey() instanceof RequestLifecycle lc) {
                        ReflectionTestUtils.setField(lc, lcField, value);
                    }
                }
            }
        }
    }

    public static RequestScheduler create(
            RequestLifecycle lifecycle,
            FlexlbConfig config,
            RequestRouteSelector router,
            RequestPreemption preemption,
            CapacityNotifier availability,
            SchedulingQueue queue) {
        var scheduler =
                config.isQueue()
                        ? queued(config, router, preemption, lifecycle, availability, queue)
                        : direct(router, lifecycle);
        var runtime = forOwner(lifecycle);
        if (runtime != null) bind(scheduler, lifecycle, runtime);
        else schedulerLifecycles.put(scheduler, lifecycle);
        return scheduler;
    }

    public static QueuedRequestScheduler queued(
            FlexlbConfig config,
            RequestRouteSelector router,
            RequestPreemption preemption,
            RequestLifecycle lifecycle,
            CapacityNotifier availability,
            SchedulingQueue queue) {
        var repo = (RequestRepository) ReflectionTestUtils.getField(lifecycle, "repository");
        var q =
                new QueuedRequestScheduler(
                        config, lifecycle, repo, router, preemption, availability, queue);
        bindScheduler(lifecycle, q);
        var runtime = forOwner(lifecycle);
        if (runtime != null) bind(q, lifecycle, runtime);
        return q;
    }

    public static void bindScheduler(RequestLifecycle lifecycle, RequestScheduler scheduler) {
        Objects.requireNonNull(lifecycle, "lifecycle");
        Objects.requireNonNull(scheduler, "scheduler");
        schedulerLifecycles.put(scheduler, lifecycle);
        lifecycleSchedulers.put(lifecycle, scheduler);
    }

    public static void bind(RequestLifecycle owner, SchedulerTestServices runtime) {
        owners.put(owner, runtime);
        var bound = scheduler(owner);
        if (bound != null) {
            owners.put(bound, runtime);
            bindScheduler(owner, bound);
        }
    }

    public static void bind(RequestScheduler scheduler, RequestLifecycle owner, SchedulerTestServices runtime) {
        owners.put(owner, runtime);
        owners.put(scheduler, runtime);
        bindScheduler(owner, scheduler);
    }

    public static DirectRequestScheduler direct(
            RequestRouteSelector router, RequestLifecycle lifecycle) {
        var d = new DirectRequestScheduler(router, lifecycle);
        bindScheduler(lifecycle, d);
        var runtime = forOwner(lifecycle);
        if (runtime != null) bind(d, lifecycle, runtime);
        return d;
    }

    public static void submitRequestWork(RouteExecutionTracker tracker, Runnable task) {
        ReflectionTestUtils.invokeMethod(tracker, "submitWork", task);
    }

    public static void onWorkerRequestEvent(
            RouteExecutionTracker tracker,
            RequestContext context,
            RequestRoute route,
            org.flexlb.worker.endpoint.WorkerRequestEvent event) {
        tracker.onWorkerRequestEvent(context, route, event);
    }

    public static void setSchedulingDiagnostics(
            RequestContext context, Map<String, Object> diagnostics) {
        context.telemetry().setSchedulingDiagnostics(diagnostics);
    }

    public TaskTimer taskTimer() {
        return taskTimer;
    }

    public Executor tasks() {
        return task -> {
            Throwable prior;
            synchronized (executionTracker) {
                prior = (Throwable) ReflectionTestUtils.getField(executionTracker, "processingFailure");
            }
            try {
                ReflectionTestUtils.invokeMethod(
                        executionTracker,
                        "submitWork",
                        (Runnable)
                                () -> {
                                    try {
                                        task.run();
                                    } catch (RuntimeException | Error ignored) {
                                        // Isolated test tasks do not poison processingFailure.
                                    }
                                });
            } catch (RuntimeException | Error failure) {
                synchronized (executionTracker) {
                    ReflectionTestUtils.setField(executionTracker, "processingFailure", prior);
                }
                throw failure;
            }
        };
    }

    public RequestLifecycle newPassiveLifecycle(
            FlexlbConfig config,
            DecodeResources.AdmissionCapacity capacity,
            TheoryCacheHitReporter trace) {
        var lifecycle = newLifecycle(config, capacity, trace);
        var passive =
                new PassiveScheduler(
                        config.isQueue()
                                ? StrategyErrorType.QUEUE_TIMEOUT
                                : StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
        bind(passive, lifecycle, this);
        return lifecycle;
    }

    public RequestLifecycle newLifecycle(
            FlexlbConfig config,
            DecodeResources.AdmissionCapacity capacity,
            TheoryCacheHitReporter trace) {
        var lifecycle =
                new RequestLifecycle(requests, timer, responseDispatcher, executionTracker, trace);
        owners.put(lifecycle, this);
        synchronized (schedulerLock) {
            if (primaryLifecycle == null) primaryLifecycle = lifecycle;
        }
        return lifecycle;
    }

    public void registerScheduler(RequestScheduler scheduler) {
        synchronized (schedulerLock) {
            checkState(isAccepting(), "scheduler is closed");
            checkState(this.scheduler == null, "scheduler already registered");
            this.scheduler = Objects.requireNonNull(scheduler, "scheduler");
            owners.put(scheduler, this);
            var lc = lifecycle(scheduler);
            if (lc != null) {
                primaryLifecycle = lc;
                owners.put(lc, this);
                bindScheduler(lc, scheduler);
            }
        }
    }

    public ShutdownResult shutdown(ShutdownMode requestedMode, Duration timeout) {
        Objects.requireNonNull(requestedMode, "requestedMode");
        Objects.requireNonNull(timeout, "timeout");
        if (timeout.isNegative()) {
            throw new IllegalArgumentException("shutdown timeout must not be negative");
        }
        var lifecycle = primaryLifecycle();
        lifecycle.checkShutdownThread();
        synchronized (this) {
            if (requests.isClosed()) {
                boolean drained =
                        requestedMode == ShutdownMode.DRAIN && requests.liveRequestCount() == 0;
                return new ShutdownResult(
                        requestedMode,
                        drained ? ShutdownMode.DRAIN : ShutdownMode.IMMEDIATE,
                        drained);
            }
            boolean drained = false;
            Throwable shutdownFailure = null;
            try {
                drained =
                        shutdownScheduling(
                                lifecycle,
                                executionTracker,
                                requests,
                                tasks,
                                timer,
                                dispatcher,
                                responseDispatcher,
                                endpoints,
                                requestedMode == ShutdownMode.DRAIN
                                        ? com.google.common.math.LongMath.saturatedAdd(
                                                System.nanoTime(), timeout.toNanos())
                                        : System.nanoTime());
            } catch (Throwable cause) {
                shutdownFailure = cause;
            }
            shutdownFailure = Failures.run(shutdownFailure, this::closeTimers);
            synchronized (schedulerLock) {
                shutdownFailure = Failures.append(failure(this), shutdownFailure);
            }
            Failures.rethrow(shutdownFailure, "Scheduler shutdown failed");
            return new ShutdownResult(
                    requestedMode,
                    requestedMode == ShutdownMode.DRAIN && drained
                            ? ShutdownMode.DRAIN
                            : ShutdownMode.IMMEDIATE,
                    requestedMode == ShutdownMode.DRAIN && drained);
        }
    }

    public static boolean shutdownScheduling(
            RequestLifecycle lifecycle,
            RouteExecutionTracker executionTracker,
            RequestRepository requests,
            ExecutorService tasks,
            ExpirationTimer timer,
            EngineRequestCanceller dispatcher,
            ResponseDispatcher responses,
            EndpointRegistry endpoints,
            long deadlineNanos) {
        var scheduler = scheduler(lifecycle);
        if (scheduler != null) scheduler.checkShutdownThread();
        lifecycle.checkShutdownThread();
        requests.stopAccepting();
        boolean drained = false;
        Throwable problem = null;
        try {
            drained = requests.awaitResponses(deadlineNanos);
        } catch (Throwable cause) {
            problem = cause;
        }
        requests.closeRegistration();
        Set<RequestLifecycle> lifecycles = new LinkedHashSet<>();
        lifecycles.add(lifecycle);
        for (var request : requests.snapshotActive()) {
            var owner = requests.ownerOf(request);
            if (owner != null) lifecycles.add(owner);
        }
        Set<RequestScheduler> schedulers = new LinkedHashSet<>();
        for (var owner : lifecycles) {
            var bound = scheduler(owner);
            if (bound != null) schedulers.add(bound);
        }
        for (var bound : schedulers) problem = Failures.run(problem, bound::close);
        for (var owner : lifecycles) {
            problem = Failures.run(problem, owner::cancelActiveRequestsOnShutdown);
        }
        problem = Failures.run(problem, dispatcher::awaitStops);
        problem = Failures.run(problem, executionTracker::awaitWork);
        problem = Failures.run(problem, endpoints::close);
        problem = Failures.run(problem, dispatcher::awaitStops);
        problem = Failures.run(problem, timer::close);
        problem = Failures.run(problem, executionTracker::awaitWork);
        for (var owner : lifecycles) {
            problem = Failures.run(problem, owner::closeRemainingRequestsOnShutdown);
        }
        problem = Failures.run(problem, executionTracker::awaitWork);
        problem = Failures.run(problem, dispatcher::awaitStops);
        problem = Failures.run(problem, tasks::close);
        problem = Failures.run(problem, responses::close);
        for (var owner : lifecycles) problem = Failures.run(problem, owner::throwIfRequestFailed);
        if (requests.liveRequestCount() != 0) {
            problem =
                    Failures.append(
                            problem,
                            new IllegalStateException(
                                    "remaining active requests at shutdown: "
                                            + requests.liveRequestCount()));
        }
        Failures.rethrow(problem, "fixture shutdown failed");
        return drained;
    }

    public static Throwable failure(SchedulerTestServices fixture) {
        synchronized (owners) {
            for (var entry : owners.entrySet()) {
                if (entry.getValue() != fixture) continue;
                if (entry.getKey() instanceof RequestLifecycle lc) {
                    var f = (Throwable) ReflectionTestUtils.getField(lc, "processingFailure");
                    if (f != null) return f;
                }
            }
        }
        var trackerFailure =
                (Throwable) ReflectionTestUtils.getField(fixture.executionTracker, "processingFailure");
        if (trackerFailure != null) return trackerFailure;
        return fixture.failure;
    }

    public RequestRepository requests() {
        return requests;
    }

    public ResponseDispatcher responseDispatcher() {
        return responseDispatcher;
    }

    public RouteExecutionTracker executionTracker() {
        return executionTracker;
    }

    public ExpirationTimer deadlines() {
        return timer;
    }

    boolean isAccepting() {
        return !requests.isStopping() && !requests.isClosed();
    }

    void recordFailure(Throwable cause) {
        synchronized (schedulerLock) {
            failure = Failures.append(failure, cause);
        }
    }

    @Scheduled(fixedRate = EXPIRATION_MAINTENANCE_INTERVAL_MS)
    void maintainExpiration() {
        if (requests.isClosed()) return;
        long ttlMs = TERMINAL_RETENTION_MS;
        long nowMs = clock.getAsLong();
        Throwable problem =
                Failures.run(
                        null,
                        () ->
                                requests.expireArchivedRecords(
                                        com.google.common.math.LongMath.saturatedSubtract(
                                                nowMs, ttlMs)));
        problem =
                Failures.run(
                        problem,
                        () -> endpoints.evictExpiredOrphans(ttlMs, requests::retainsIdentity));
        Failures.rethrow(problem, "expiration maintenance failed");
    }

    @Scheduled(fixedRateString = "${report.interval.ms:2000}")
    void report() {
        if (requests.isClosed()) return;
        try {
            deliveryReporter.reportSchedulerInflight(
                    requests.liveRequestCount(), requests.oldestLiveRequestAgeMs());
        } catch (RuntimeException problem) {
            warnIsolated("Failed to report scheduler inflight metrics", problem);
        }
        reportEndpoints(
                "Prefill",
                () -> endpoints.<PrefillEndpoint>endpoints(RoleType.PREFILL, null),
                deliveryReporter::reportPrefill,
                (address, endpoint) -> requestReporter.reportPrefillQueueDepth(address, 0));
        reportEndpoints(
                "Decode",
                () -> endpoints.<DecodeEndpoint>endpoints(RoleType.DECODE, null),
                deliveryReporter::reportDecode,
                (address, endpoint) ->
                        requestReporter.reportDecodePreemption(address, endpoint.stats()));
    }

    RequestLifecycle primaryLifecycle() {
        synchronized (schedulerLock) {
            if (primaryLifecycle != null) return primaryLifecycle;
            var lc =
                    new RequestLifecycle(
                            requests,
                            timer,
                            responseDispatcher,
                            executionTracker,
                            org.mockito.Mockito.mock(TheoryCacheHitReporter.class));
            var passive = new PassiveScheduler(StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
            owners.put(lc, this);
            owners.put(passive, this);
            bindScheduler(lc, passive);
            primaryLifecycle = lc;
            return primaryLifecycle;
        }
    }

    RequestScheduler registeredScheduler() {
        synchronized (schedulerLock) {
            return scheduler;
        }
    }

    void closeTimers() {
        Throwable problem = Failures.run(null, deadlineTimerExecutor::close);
        problem = Failures.run(problem, cleanupTimerExecutor::close);
        Failures.rethrow(problem, "fixture timers failed to close");
    }

    private static <T extends WorkerEndpoint> void reportEndpoints(
            String role,
            Supplier<List<T>> snapshot,
            Consumer<T> batchMetrics,
            BiConsumer<String, T> admissionMetrics) {
        List<T> endpoints;
        try {
            endpoints = snapshot.get();
        } catch (RuntimeException problem) {
            warnIsolated("Failed to snapshot " + role + " endpoints for metrics", problem);
            return;
        }
        for (T entry : endpoints) {
            try {
                batchMetrics.accept(entry);
            } catch (RuntimeException problem) {
                warnIsolated(
                        "Failed to report "
                                + role
                                + " endpoint metrics: endpoint="
                                + entry.ipPort(),
                        problem);
            }
            try {
                admissionMetrics.accept(entry.ipPort(), entry);
            } catch (RuntimeException problem) {
                warnIsolated(
                        "Failed to report "
                                + role
                                + " admission metrics: endpoint="
                                + entry.ipPort(),
                        problem);
            }
        }
    }

    private static void warnIsolated(String message, RuntimeException problem) {
        try {
            Logger.warn(message, problem);
        } catch (Throwable ignored) {
            // Telemetry must never couple otherwise independent metric leaves.
        }
    }

    /**
     * Minimal scheduler stub for protocol tests that drive placement events explicitly.
     */
    public static class PassiveScheduler implements RequestScheduler {
        private final StrategyErrorType timeoutError;

        public PassiveScheduler(StrategyErrorType timeoutError) {
            this.timeoutError = timeoutError;
        }

        @Override
        public void start() {}

        @Override
        public void scheduleRequest(RequestContext request) {}

        @Override
        public void removeRequest(RequestContext request) {}

        @Override
        public StrategyErrorType schedulingTimeoutError() {
            return timeoutError;
        }

        @Override
        public void stop() {}

        @Override
        public boolean awaitStopped(long deadlineNanos) {
            return true;
        }

        @Override
        public void close() {}
    }

    /**
     * Test submission helper pairing a {@link RequestLifecycle} with its {@link RequestScheduler}.
     */
    public record SubmissionEntry(RequestLifecycle lifecycle, RequestScheduler scheduler) {
        public CompletableFuture<Response> submit(RequestContext context) {
            return submit(context, () -> {});
        }

        public CompletableFuture<Response> submit(RequestContext context, Runnable onRegistered) {
            var timeoutError = scheduler == null ? null : scheduler.schedulingTimeoutError();
            var future = lifecycle.register(context, timeoutError, onRegistered);
            if (!future.isDone() && context.isOpenForPlanning()) {
                try {
                    Objects.requireNonNull(scheduler, "request scheduler not bound")
                            .scheduleRequest(context);
                } catch (RuntimeException failure) {
                    var response =
                            Response.buildErrorResponse(
                                    StrategyErrorType.DISPATCH_FAILED, failure.getMessage());
                    lifecycle.failBeforeCommit(context, response);
                    return context.getFuture();
                }
            }
            return future;
        }

        public RequestState cancel(String id, CancelReason reason) {
            return lifecycle.cancel(id, reason);
        }

        public RequestState cancel(String id, CancelReason reason, RequestPhase phase) {
            return lifecycle.cancel(id, reason, phase);
        }

        public RequestState cancel(RequestContext ctx, CancelReason reason) {
            return lifecycle.cancel(ctx, reason);
        }
    }
}
