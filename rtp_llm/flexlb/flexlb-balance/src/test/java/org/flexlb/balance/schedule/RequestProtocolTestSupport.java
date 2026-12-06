package org.flexlb.balance.schedule;

import org.flexlb.balance.queue.OrderedRequestQueue;
import org.flexlb.balance.request.Request;
import org.flexlb.balance.request.Response;
import org.flexlb.balance.schedule.RequestContext.SelectionAttempt;
import org.flexlb.balance.strategy.RoleSelection;
import org.flexlb.balance.strategy.SelectionResult;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.endpoint.DecodeEndpoint;
import org.flexlb.worker.endpoint.DecodeResources;
import org.flexlb.worker.endpoint.PrefillEndpoint;
import org.flexlb.worker.endpoint.RequestEventType;
import org.flexlb.worker.endpoint.StrategyErrorType;
import org.flexlb.worker.endpoint.WorkerEndpoint;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BooleanSupplier;

import static org.flexlb.balance.schedule.WorkerEventTestSupport.RequestEvent;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Shared lifecycle primitives for scheduler contract tests.
 */
final class RequestProtocolTestSupport {
    private static final ResponseDispatcher TEST_RESPONSE_DISPATCHER = new ResponseDispatcher(1);

    private RequestProtocolTestSupport() {}

    static SelectedRoute plan(RequestContext context, RequestRoute routing) {
        return new SelectedRoute(context, routing, admissionHandle(context));
    }

    static SelectionAttempt admissionHandle(RequestContext context) {
        var lifecycle = SchedulerTestSupport.ownerOf(context);
        if (lifecycle != null
                && SchedulerTestSupport.repository(lifecycle) != null
                && SchedulerTestSupport.repository(lifecycle).isCurrent(context)
                && context.currentSelectionAttempt() != null) {
            return context.currentSelectionAttempt();
        }
        if (lifecycle == null) {
            lifecycle = lifecycleMock();
            SchedulerTestSupport.bindOwner(context, lifecycle);
        }
        if (context.getFuture() == null) {
            context.setFuture(new CompletableFuture<>());
        }
        register(
                context,
                context.getRequestId(),
                System.currentTimeMillis(),
                Long.MAX_VALUE,
                60_000L,
                StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
        if (context.currentSelectionAttempt() == null) context.beginRouteSelection();
        return context.currentSelectionAttempt();
    }

    static RequestLifecycle lifecycleMock() {
        var config = SchedulingTestConfig.newConfig();
        var service = org.mockito.Mockito.mock(org.flexlb.config.ConfigService.class);
        org.mockito.Mockito.when(service.loadBalanceConfig()).thenReturn(config);
        var lifecycle =
                SchedulerTestSupport.create(
                        service,
                        org.mockito.Mockito.mock(
                                org.flexlb.balance.metrics.DeliveryMetricsReporter.class),
                        org.mockito.Mockito.mock(
                                org.flexlb.balance.metrics.RequestSchedulerReporter.class),
                        org.mockito.Mockito.mock(
                                org.flexlb.balance.requestlog.TheoryCacheHitReporter.class));
        org.mockito.Mockito.doReturn(null)
                .when(lifecycle)
                .register(
                        org.mockito.ArgumentMatchers.any(),
                        org.mockito.ArgumentMatchers.any(),
                        org.mockito.ArgumentMatchers.any());
        return lifecycle;
    }

    static void register(
            RequestContext context,
            String requestId,
            long nowMs,
            long expiresAtMs,
            long inactivityTimeoutMs,
            StrategyErrorType timeoutError) {
        register(
                context,
                requestId,
                nowMs,
                expiresAtMs,
                inactivityTimeoutMs,
                timeoutError,
                context.getFuture());
    }

    static void register(
            RequestContext context,
            String requestId,
            long nowMs,
            long expiresAtMs,
            long inactivityTimeoutMs,
            StrategyErrorType timeoutError,
            CompletableFuture<Response> future) {
        if (context.isRegistered()) return;
        if (context.getRequest() == null) {
            context.setRequest(Request.builder().requestId(requestId).build());
        }
        context.setSchedulingMetadata(
                SchedulingMetadata.of(context.getPriority(), null, expiresAtMs, 50));
        var owner = SchedulerTestSupport.ownerOf(context);
        var repo = owner == null ? null : SchedulerTestSupport.repository(owner);
        if (repo != null && !org.mockito.Mockito.mockingDetails(repo).isMock()) {
            var responseFuture =
                    future instanceof ResponseDispatcher.RequestFuture rf ? rf : newTestFuture();
            repo.register(
                    context,
                    owner,
                    responseFuture,
                    inactivityTimeoutMs,
                    StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
            if (!(future instanceof ResponseDispatcher.RequestFuture)) {
                ReflectionTestUtils.setField(context, "future", future);
            }
        } else {
            context.register(
                    future instanceof ResponseDispatcher.RequestFuture response ? response : null,
                    nowMs,
                    inactivityTimeoutMs,
                    StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
            if (!(future instanceof ResponseDispatcher.RequestFuture)) {
                context.setFuture(future);
            }
        }
    }

    static ResponseDispatcher.RequestFuture newTestFuture() {
        var holder = new ResponseDispatcher.RequestFuture[1];
        holder[0] =
                new ResponseDispatcher.RequestFuture(
                        TEST_RESPONSE_DISPATCHER,
                        (kind, response, failure) ->
                                switch (kind) {
                                    case RESPONSE -> holder[0].completeOwned(response);
                                    case FAILURE -> holder[0].completeExceptionallyOwned(failure);
                                    case CANCELLATION -> holder[0].cancelOwned();
                                });
        return holder[0];
    }

    static RequestLifecycle schedulerMock() {
        return lifecycleMock();
    }

    static SelectionAttempt admissionForInvocation(org.mockito.invocation.InvocationOnMock call) {
        RequestContext context = call.getArgument(0);
        SchedulerTestSupport.bindOwner(context, (RequestLifecycle) call.getMock());
        return admissionHandle(context);
    }

    static RequestLifecycle placementLifecycle(SelectionAttempt operation) {
        return SchedulerTestSupport.ownerOf(operation.requestContext());
    }

    static RequestRoute planRouting(SelectedRoute plan) {
        return plan.route;
    }

    static RequestRoute selectionOf(RequestRoute route) {
        return route;
    }

    static RequestRoute mockSelectedRoute(RequestContext context) {
        var prefill = org.mockito.Mockito.mock(PrefillEndpoint.class);
        var status = new org.flexlb.worker.status.ServerStatus();
        status.setRequestId(context.getRequestId());
        status.setRole(RoleType.PREFILL);
        status.setSuccess(true);
        return mockSelectedRoute(
                context, java.util.List.of(SelectionTestSupport.metadata(prefill, status, 0L)));
    }

    static RequestRoute mockSelectedRoute(
            RequestContext context, java.util.List<RoleSelection> roles) {
        var registered = new java.util.ArrayList<RoleSelection>();
        for (var role : roles) {
            if (role.role().supportsPrefill() && role.registration() == null) {
                var record = org.mockito.Mockito.mock(PrefillEndpoint.RequestRegistration.class);
                org.mockito.Mockito.doReturn(context.getRequestId()).when(record).requestId();
                registered.add(
                        SelectionTestSupport.prefill(
                                (PrefillEndpoint) role.endpoint(),
                                role.toServerStatus(context.getRequestId()),
                                role.computeTokens(),
                                record));
            } else {
                registered.add(role);
            }
        }
        var route =
                org.mockito.Mockito.mock(
                        RequestRoute.class,
                        org.mockito.Mockito.withSettings()
                                .useConstructor(
                                        context.getRequestId(),
                                        context.getConfig().getRequestLifecycle(),
                                        registered)
                                .defaultAnswer(org.mockito.Mockito.CALLS_REAL_METHODS));
        SchedulerTestSupport.associateRoute(route, context);
        return route;
    }

    static RequestLifecycle.RouteCommitResult committed(RequestRoute selected, RequestRoute route) {
        recordPrefillReservation(selected);
        var context = SchedulerTestSupport.contextOf(selected);
        var operation = context.currentSelectionAttempt();
        long now = System.currentTimeMillis();
        synchronized (context) {
            context.tryCommitRoute(
                    operation, selected, now, 0L, StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
        }
        return RequestLifecycle.RouteCommitResult.committed();
    }

    static boolean recordPrefillReservation(RequestRoute route) {
        assertNotNull(route.prefillRegistration());
        return true;
    }

    static DecodeEndpoint decodeEndpoint() {
        DecodeEndpoint endpoint = org.mockito.Mockito.mock(DecodeEndpoint.class);
        org.mockito.Mockito.when(endpoint.acceptsNewRequests())
                .thenAnswer(
                        call ->
                                !endpoint.hasStoppedAcceptingRequests()
                                        && (endpoint.getStatus() == null
                                                || endpoint.getStatus()
                                                        .isAvailableForScheduling()));
        org.mockito.Mockito.lenient()
                .when(
                        endpoint.allowsPriority(
                                org.mockito.ArgumentMatchers.anyInt(),
                                org.mockito.ArgumentMatchers.anyLong()))
                .thenReturn(true);
        org.mockito.Mockito.lenient()
                .when(endpoint.registrationState(org.mockito.ArgumentMatchers.any()))
                .thenReturn(DecodeResources.RegistrationState.NOT_REGISTERED);
        org.mockito.Mockito.lenient()
                .when(endpoint.releaseRequest(org.mockito.ArgumentMatchers.any()))
                .thenReturn(true);
        org.mockito.Mockito.lenient()
                .when(
                        endpoint.tryRegisterSelection(
                                org.mockito.ArgumentMatchers.anyString(),
                                org.mockito.ArgumentMatchers.any(),
                                org.mockito.ArgumentMatchers.anyLong(),
                                org.mockito.ArgumentMatchers.anyLong(),
                                org.mockito.ArgumentMatchers.anyInt()))
                .thenAnswer(
                        call ->
                                new WorkerEndpoint.Registration<>(
                                        WorkerEndpoint.RegistrationStatus.REGISTERED,
                                        new DecodeEndpoint.RequestRegistration(
                                                1L, call.getArgument(0))));
        return endpoint;
    }

    static boolean publish(Publication action) {
        action.publish();
        return action.published();
    }

    static boolean closeRegistrationAndAwaitScheduling(RequestLifecycle lifecycle) {
        if (!SchedulerTestSupport.repository(lifecycle).closeRegistration()) return false;
        var scheduler = SchedulerTestServices.scheduler(lifecycle);
        if (scheduler != null) scheduler.close();
        return true;
    }

    static boolean closeRegistrationAndAwaitScheduling(RequestScheduler scheduler) {
        return closeRegistrationAndAwaitScheduling(SchedulerTestSupport.lifecycle(scheduler));
    }

    static void expireInactiveRequest(
            RequestLifecycle lifecycle, RequestContext context, long nowMs) {
        if (context == null) return;
        var deadline = context.deadlines().inactivity();
        if (deadline != null) lifecycle.onDeadline(deadline, nowMs);
        SchedulerTestSupport.awaitRequestWork(SchedulerTestSupport.runtime(lifecycle));
    }

    static void expireInactiveRequest(
            RequestScheduler scheduler, RequestContext context, long nowMs) {
        expireInactiveRequest(SchedulerTestSupport.lifecycle(scheduler), context, nowMs);
    }

    static SelectionAttempt beginAdmission(RequestLifecycle lifecycle, RequestContext context) {
        return SchedulerTestSupport.claim(lifecycle, context.getRequestId(), context.getFuture());
    }

    static SelectionAttempt beginAdmission(RequestScheduler scheduler, RequestContext context) {
        return beginAdmission(SchedulerTestSupport.lifecycle(scheduler), context);
    }

    @SuppressWarnings("unchecked")
    static <T> T field(RequestContext context, String name) {
        return (T)
                switch (name) {
                    case "requestDeadline" -> context.deadlines().request();
                    case "decisionDeadline" -> context.deadlines().visibility();
                    case "inactivityDeadline" -> context.deadlines().inactivity();
                    case "cancellationReason" -> context.cancellationReason();
                    default -> ReflectionTestUtils.getField(context, name);
                };
    }

    static boolean recordCancellation(
            RequestLifecycle lifecycle,
            RequestContext context,
            CancelReason reason,
            String detail) {
        var error =
                reason == CancelReason.DEADLINE_EXCEEDED
                        ? StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED
                        : StrategyErrorType.REQUEST_CANCELLED;
        synchronized (context) {
            return context.endPending(
                            reason,
                            reason == CancelReason.DEADLINE_EXCEEDED
                                    ? RequestState.State.TIMED_OUT
                                    : RequestState.State.CANCELLED,
                            null,
                            error,
                            detail,
                            System.currentTimeMillis())
                    != null;
        }
    }

    static RequestScheduler injectPlacementDependencies(
            RequestLifecycle owner,
            org.flexlb.config.ConfigService service,
            org.flexlb.balance.strategy.RequestRouteSelector router,
            org.flexlb.balance.metrics.DeliveryMetricsReporter reporter,
            RequestPreemption eviction,
            org.flexlb.worker.endpoint.CapacityNotifier availability) {
        var config = service.loadBalanceConfig();
        var runtime = SchedulerTestSupport.runtime(owner);
        var previous = SchedulerTestServices.scheduler(owner);
        if (previous != null) {
            previous.close();
        }
        ReflectionTestUtils.setField(runtime, "scheduler", null);
        RequestScheduler scheduler =
                config.isQueue()
                        ? org.mockito.Mockito.mock(
                                QueuedRequestScheduler.class,
                                org.mockito.Mockito.withSettings()
                                        .useConstructor(
                                                config,
                                                owner,
                                                runtime.requests(),
                                                router,
                                                eviction,
                                                availability,
                                                new OrderedRequestQueue(
                                                        config.isPriorityOrdering()))
                                        .defaultAnswer(org.mockito.Mockito.CALLS_REAL_METHODS))
                        : org.mockito.Mockito.mock(
                                DirectRequestScheduler.class,
                                org.mockito.Mockito.withSettings()
                                        .useConstructor(router, owner)
                                        .defaultAnswer(org.mockito.Mockito.CALLS_REAL_METHODS));
        SchedulerTestServices.bind(scheduler, owner, runtime);
        runtime.registerScheduler(scheduler);
        scheduler.start();
        return scheduler;
    }

    static void close(RequestLifecycle lifecycle) {
        close(SchedulerTestServices.scheduler(lifecycle));
    }

    static void close(RequestScheduler scheduler) {
        if (scheduler == null) return;
        SchedulerTestSupport.runtime(scheduler).requests().stopAccepting();
        if (scheduler instanceof QueuedRequestScheduler queue) queue.close();
    }

    static int queuedCount(RequestScheduler scheduler) {
        if (!(scheduler instanceof QueuedRequestScheduler queue)) return 0;
        var lock = (ReentrantLock) ReflectionTestUtils.getField(queue, "lock");
        lock.lock();
        try {
            var ordered = (OrderedRequestQueue) ReflectionTestUtils.getField(queue, "orderedQueue");
            return ordered.size();
        } finally {
            lock.unlock();
        }
    }

    static CompletableFuture<Response> submitForManualPlacement(
            RequestScheduler owner, RequestContext context) {
        return SchedulerTestSupport.lifecycle(owner)
                .register(context, owner.schedulingTimeoutError(), () -> {});
    }

    static CompletableFuture<Response> submitForManualPlacement(
            RequestLifecycle owner, RequestContext context) {
        var scheduler = SchedulerTestServices.scheduler(owner);
        var timeoutError =
                scheduler != null
                        ? scheduler.schedulingTimeoutError()
                        : (context != null
                                        && context.getConfig() != null
                                        && context.getConfig().isQueue()
                                ? StrategyErrorType.QUEUE_TIMEOUT
                                : StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
        return owner.register(context, timeoutError, () -> {});
    }

    static void applyPrefillStatus(
            RequestLifecycle lifecycle,
            PrefillEndpoint source,
            RoleType role,
            PrefillEndpoint.PrefillRequestStatus status) {
        applyPrefillStatus(
                lifecycle,
                SchedulerTestSupport.repository(lifecycle)
                        .findActive(status.registration().requestId()),
                source,
                role,
                status);
    }

    static void applyPrefillStatus(
            RequestLifecycle lifecycle,
            RequestContext context,
            PrefillEndpoint source,
            RoleType role,
            PrefillEndpoint.PrefillRequestStatus status) {
        if (context == null) return;
        SchedulerTestServices.executionTracker(lifecycle)
                .onWorkerRequestEvent(
                        context,
                        context.committedRoute(),
                        new org.flexlb.worker.endpoint.WorkerRequestEvent(
                                status.registration(),
                                role,
                                source,
                                status.eventType(),
                                status.errorCode(),
                                null,
                                System.currentTimeMillis()));
        SchedulerTestSupport.awaitRequestWork(SchedulerTestSupport.runtime(lifecycle));
    }

    static void applyDecodeStatus(
            RequestLifecycle lifecycle,
            DecodeEndpoint source,
            DecodeResources.DecodeRequestStatus status) {
        applyDecodeStatus(
                lifecycle,
                SchedulerTestSupport.repository(lifecycle)
                        .findActive(status.reservation().requestId()),
                source,
                status);
    }

    static void applyDecodeStatus(
            RequestLifecycle lifecycle,
            RequestContext context,
            DecodeEndpoint source,
            DecodeResources.DecodeRequestStatus status) {
        if (context == null) return;
        var route = context.committedRoute();
        if (route == null || route.decodeEndpoint() != source) return;
        var kind =
                status.kind() == DecodeResources.DecodeRequestStatus.Kind.FINISHED
                        ? status.errorCode() == 0L
                                ? RequestEventType.COMPLETED
                                : RequestEventType.FAILED
                        : RequestEventType.ALLOCATED;
        WorkerEventTestSupport.publish(
                lifecycle,
                context,
                new RequestEvent(
                        route,
                        status.reservation(),
                        RoleType.DECODE,
                        null,
                        kind,
                        status.errorCode(),
                        null,
                        System.currentTimeMillis()));
        SchedulerTestSupport.awaitRequestWork(SchedulerTestSupport.runtime(lifecycle));
    }

    static void expireInactivity(
            RequestLifecycle lifecycle,
            RequestContext context,
            ExpirationTimer.Token exact,
            long nowMs) {
        lifecycle.onDeadline(exact, nowMs);
        SchedulerTestSupport.awaitRequestWork(SchedulerTestSupport.runtime(lifecycle));
    }

    static RequestContext context(FlexlbConfig config, long requestId) {
        Request request =
                Request.builder().requestId(String.valueOf(requestId)).seqLen(16L).build();
        SchedulingTestConfig.configureRequiredValues(config);
        RequestContext context = new RequestContext(config);
        context.setRequest(request);
        context.setSchedulingMetadata(
                SchedulingMetadata.of(
                        50, null, System.currentTimeMillis() + TimeUnit.MINUTES.toMillis(1), 50));
        return context;
    }

    static void bind(RequestLifecycle lifecycle, Registered registered) {
        SelectionAttempt admission =
                SchedulerTestSupport.claim(
                        lifecycle, registered.item().requestId(), registered.future());
        try (var ignored = finishOnExit(admission)) {
            assertNotNull(admission);
            assertEquals(
                    SelectionResult.Status.SUCCESS,
                    commitRoute(lifecycle, registered.item(), publication(() -> true)));
        }
    }

    static AdmissionCompletion finishOnExit(SelectionAttempt handle) {
        var owner = handle == null ? null : SchedulerTestSupport.ownerOf(handle.requestContext());
        return () -> {
            if (handle != null && owner != null) {
                owner.endSelection(handle);
            }
        };
    }

    static SelectionResult.Status commitRoute(
            RequestLifecycle lifecycle, RequestRoute route, Publication action) {
        var context = SchedulerTestSupport.contextOf(route);
        if (context == null && lifecycle != null) {
            context = SchedulerTestSupport.repository(lifecycle).findActive(route.requestId());
        }
        var admission = context.currentSelectionAttempt();
        if (admission == null || !context.canPublishRoute(admission)) {
            return SelectionResult.Status.CLOSED;
        }
        Throwable failure = org.flexlb.util.Failures.run(null, action::publish);
        boolean published = action.published();
        boolean recorded = published && context.canPublishRoute(admission);
        if (recorded) {
            long nowMs = System.currentTimeMillis();
            synchronized (context) {
                recorded =
                        context.tryCommitRoute(
                                admission,
                                route,
                                nowMs,
                                0L,
                                StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
            }
            if (recorded) {
                SchedulerTestSupport.runtime(lifecycle)
                        .responseDispatcher()
                        .dispatchResponse(context.requestFuture(), route.successResponse());
                SchedulerTestServices.executionTracker(lifecycle).onRouteCommitted(context);
            }
        }
        if (!recorded) {
            failure =
                    org.flexlb.util.Failures.append(
                            failure, org.flexlb.util.Failures.run(null, route::rollbackSelections));
        }
        org.flexlb.util.Failures.rethrow(failure, "test publication failed");
        return recorded
                ? SelectionResult.Status.SUCCESS
                : context.canPublishRoute(admission)
                        ? SelectionResult.Status.BLOCKED
                        : SelectionResult.Status.CLOSED;
    }

    static SelectionResult.Status commitRoute(
            RequestScheduler scheduler, RequestRoute route, Publication action) {
        return commitRoute(SchedulerTestSupport.lifecycle(scheduler), route, action);
    }

    static SelectionResult.Status commitRoute(RequestLifecycle lifecycle, Registered registered) {
        SelectionAttempt admission =
                SchedulerTestSupport.claim(
                        lifecycle, registered.item().requestId(), registered.future());
        try (var ignored = finishOnExit(admission)) {
            assertNotNull(admission);
            return commitRoute(lifecycle, registered.item(), publication(() -> true));
        }
    }

    static Publication publication(BooleanSupplier action) {
        return new Publication() {
            private boolean published;

            @Override
            public void publish() {
                published = action.getAsBoolean();
            }

            @Override
            public boolean published() {
                return published;
            }
        };
    }

    static RequestLifecycle publication(RequestScheduler scheduler) {
        return SchedulerTestSupport.lifecycle(scheduler);
    }

    static RequestLifecycle publication(RequestLifecycle lifecycle) {
        return lifecycle;
    }

    static void beginRouteResult(RequestLifecycle lifecycle, Registered registered) {
        assertEquals(SelectionResult.Status.SUCCESS, commitRoute(lifecycle, registered));
    }

    static void awaitGlobalCapacityWaiters(RequestScheduler scheduler, int expected)
            throws InterruptedException {
        awaitCondition(() -> scheduler.blockedRequestCount() == expected);
    }

    static void awaitCondition(BooleanSupplier condition) throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        while (System.nanoTime() < deadline) {
            if (condition.getAsBoolean()) return;
            Thread.sleep(1L);
        }
        assertTrue(condition.getAsBoolean(), "condition did not become true");
    }

    static void await(CountDownLatch latch) {
        try {
            if (!latch.await(5, TimeUnit.SECONDS)) {
                throw new AssertionError("latch was not released");
            }
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new AssertionError("interrupted while awaiting latch", interrupted);
        }
    }

    static void decodeRetired(
            RequestLifecycle lifecycle,
            RequestContext context,
            DecodeEndpoint source,
            DecodeEndpoint.RequestRegistration reservation) {
        var route = context.committedRoute();
        if (route == null || route.decodeEndpoint() != source) return;
        WorkerEventTestSupport.publish(
                lifecycle,
                context,
                new RequestEvent(
                        route,
                        reservation,
                        RoleType.DECODE,
                        route.decodeEndpoint(),
                        RequestEventType.ENDPOINT_CLOSED,
                        0L,
                        "Decode endpoint generation retired",
                        System.currentTimeMillis()));
    }

    static <T> T awaitResult(CompletableFuture<T> future) {
        try {
            return future.get(5L, TimeUnit.SECONDS);
        } catch (Exception failure) {
            throw new AssertionError("request result did not complete", failure);
        }
    }

    static boolean commitSelectedRoute(
            RequestContext context, SelectionAttempt selecting, RequestRoute route) {
        synchronized (context) {
            if (!context.canPublishRoute(selecting)) return false;
            return context.tryCommitRoute(
                    selecting,
                    route,
                    System.currentTimeMillis(),
                    0L,
                    StrategyErrorType.SCHEDULING_DEADLINE_EXCEEDED);
        }
    }

    /**
     * Scoped test handle holding an unpublished route and rolling back its registrations on close.
     */
    static final class SelectedRoute implements AutoCloseable {
        final RequestContext context;
        final RequestRoute route;
        private final RequestLifecycle owner;
        private SelectionAttempt operation;

        SelectedRoute(RequestContext context, RequestRoute route, SelectionAttempt operation) {
            this.context = context;
            this.route = route;
            this.operation = operation;
            this.owner = operation == null ? null : placementLifecycle(operation);
        }

        @Override
        public void close() {
            var finishing = operation;
            operation = null;
            if (finishing == null || owner == null) return;
            Throwable failure =
                    context.committedRoute() == route
                            ? null
                            : org.flexlb.util.Failures.run(null, route::rollbackSelections);
            var rollbackError =
                    failure == null
                            ? null
                            : Response.buildErrorResponse(
                                    StrategyErrorType.DISPATCH_FAILED, "route rollback failed");
            failure =
                    org.flexlb.util.Failures.run(
                            failure, () -> owner.endSelection(finishing, rollbackError));
            if (failure != null) owner.recordFailure(failure);
        }
    }

    interface AdmissionCompletion extends AutoCloseable {
        @Override
        void close();
    }

    interface Publication {
        boolean published();

        void publish();
    }

    /**
     * Pairs a registered test route with its response future for lifecycle assertions.
     */
    record Registered(RequestRoute item, CompletableFuture<Response> future) {
        RequestContext context() {
            return SchedulerTestSupport.contextOf(item);
        }
    }
}
